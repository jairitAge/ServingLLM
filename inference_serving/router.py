import pandas as pd
import random
from .logger import get_logger
from .request import Request
from .utils import get_config
from .prefill_ai import (
    estimate_decode_total_ns,
    estimate_prefill_ns,
    partition_pd_by_intensity,
)


class Router:
    def __init__(
            self, 
            num_instances, 
            schedulers, req_num, 
            routing_policy="RR", 
            seed=42
    ):
        self.schedulers = schedulers
        self.num_instances = num_instances
        self.prefill_schedulers = [s for s in schedulers if s.pd_type != "decode"]
        self.prefill_instances = len(self.prefill_schedulers)
        self.decode_schedulers = [s for s in schedulers if s.pd_type == "decode"]
        self.decode_instances = len(self.decode_schedulers)
        self.req_num = req_num
        self.routing_policy = routing_policy.upper()
        self.seed = seed
        self._rnd = random.Random(seed) if seed is not None else random
        self.instance_status = [0 for _ in range(num_instances)]
        self.prefill_rr_counter = 0
        self.decode_rr_counter = 0
        if self.routing_policy == "RR":
            self.routing_fn = self._rr_routing
        elif self.routing_policy == "RAND":
            self.routing_fn = self._rand_routing
        elif self.routing_policy == "CUSTOM":
            self.routing_fn = self._custom_routing_policy
        else:
            raise ValueError(f"Unknown routing_policy '{routing_policy}'. "
                             "Supported: RR, RAND, CUSTOM")
        self.logger = get_logger(self.__class__)

    def _rr_routing(self, request_ctr, num_instances):
        return request_ctr % num_instances

    def _rand_routing(self, request_ctr, num_instances):
        return self._rnd.randrange(num_instances)
    
    def _custom_routing_policy(self, request_ctr, num_instances):
        raise NotImplementedError("Implement custom routing policy.")

    def transfer_prefill_request(self, requests):
        for req in requests:
            instance_id = self.routing_fn(self.decode_rr_counter, self.decode_instances)
            self.decode_schedulers[instance_id].add_decode(req)
            self.decode_rr_counter += 1

    def redirect_init_to_decode(self, prefill_scheduler, req):
        """
        Remove an init-phase request from the prefill scheduler queue and append it
        to a decode scheduler so prefill+decode run colocated on decode (no prefill
        instance for this request).
        """
        if self.decode_instances <= 0:
            return
        rid = req.id
        prefill_scheduler.request = [r for r in prefill_scheduler.request if r.id != rid]
        instance_id = self.routing_fn(self.decode_rr_counter, self.decode_instances)
        self.decode_schedulers[instance_id].request.append(req)
        self.decode_rr_counter += 1
        self.logger.info(
            "Request #%d redirected to decode instance scheduler[%d] (low prefill AI)",
            rid,
            self.decode_schedulers[instance_id].instance_id,
        )

    def _build_request_list(
        self,
        row,
        index,
        instance_id,
        enable_prefix_caching,
        enable_cacheblend,
    ):
        input_length = int(row["input_toks"])
        output_length = int(row["input_toks"] + row["output_toks"])
        arrival_time_ns = int(row["arrival_time_ns"])
        input_hash_ids = None
        output_hash_ids = None
        if enable_prefix_caching or enable_cacheblend:
            input_hash_ids = row["input_tok_ids"]
            output_hash_ids = row["output_tok_ids"]
        blend_segments = None
        if enable_cacheblend and "blend_segments" in row and row["blend_segments"] is not None:
            blend_segments = row["blend_segments"]
        turn_in_session = 0
        if "turn_in_session" in row and row["turn_in_session"] is not None:
            turn_in_session = int(row["turn_in_session"])

        if enable_prefix_caching or enable_cacheblend:
            return [
                index,
                self.prefill_schedulers[0].model,
                input_length,
                output_length,
                arrival_time_ns,
                instance_id,
                input_hash_ids,
                output_hash_ids,
                blend_segments,
                turn_in_session,
            ]
        return [
            index,
            self.prefill_schedulers[0].model,
            input_length,
            output_length,
            arrival_time_ns,
            instance_id,
        ]

    def generate(
        self,
        path,
        enable_prefix_caching=False,
        enable_cacheblend=False,
        is_init=True,
        enable_pd_balance=False,
        pd_balance_ctx=None,
    ):
        path = f"../{path}"
        data = pd.read_json(path, lines=True)

        rows = []
        for index, row in data.iterrows():
            if index >= self.req_num:
                break
            rows.append((index, row))

        use_pd_balance = bool(
            enable_pd_balance
            and pd_balance_ctx
            and self.prefill_instances > 0
            and self.decode_instances > 0
        )
        if use_pd_balance:
            model = self.prefill_schedulers[0].model
            if get_config(model).get("num_local_experts"):
                self.logger.warning("PD balance is disabled for MoE models")
                use_pd_balance = False

        placed_by_balance = False
        if use_pd_balance:
            ctx = pd_balance_ctx
            fp_bits = int(ctx["fp_bits"])
            block_size = int(ctx["block_size"])
            sim_cache = None
            if enable_prefix_caching:
                from .radix_tree import RadixCache

                mem0 = self.prefill_schedulers[0].memory
                sim_cache = RadixCache(
                    node_id=0,
                    device="NPU",
                    page_size=block_size,
                    capacity=2**62,
                    kv_size=mem0.get_kv(1),
                    instance_id=-1,
                    enable_kv_cache_events=False,
                )

            sorted_rows = sorted(
                rows,
                key=lambda t: (int(t[1]["arrival_time_ns"]), int(t[0])),
            )
            if sorted_rows:
                first_ns = int(sorted_rows[0][1]["arrival_time_ns"])
                for scheduler in self.schedulers:
                    scheduler.first_arrival_time = first_ns

            win_ns = int(ctx.get("pd_balance_window_ns") or 0)
            max_part = int(ctx.get("pd_balance_max_partition_requests") or 0)
            t0_arrival = int(sorted_rows[0][1]["arrival_time_ns"]) if sorted_rows else 0

            estimates = []
            eligible_for_partition = []
            balance_ok = True
            for pos, (index, row) in enumerate(sorted_rows):
                input_length = int(row["input_toks"])
                output_toks = int(row["output_toks"])
                decode_tokens = max(0, output_toks)

                hit = 0
                toks = None
                if sim_cache is not None:
                    raw = row.get("input_tok_ids", None)
                    if raw is not None:
                        toks = list(raw)[:input_length]
                        hit = int(sim_cache.match_prefix(toks).hit_length)

                tp_p = estimate_prefill_ns(
                    model,
                    ctx["prefill_hw"],
                    ctx["prefill_tp"],
                    fp_bits,
                    input_length,
                    hit,
                    peak_tflops_fp16=ctx.get("prefill_peak_tflops_fp16"),
                    mem_bw_gbps=ctx.get("prefill_mem_bw_gbps"),
                )
                tp_d = estimate_prefill_ns(
                    model,
                    ctx["decode_hw"],
                    ctx["decode_tp"],
                    fp_bits,
                    input_length,
                    hit,
                    peak_tflops_fp16=ctx.get("decode_peak_tflops_fp16"),
                    mem_bw_gbps=ctx.get("decode_mem_bw_gbps"),
                )
                if tp_p is None or tp_d is None:
                    balance_ok = False
                    break
                td = estimate_decode_total_ns(
                    model,
                    ctx["decode_tp"],
                    fp_bits,
                    input_length,
                    decode_tokens,
                    float(ctx["decode_mem_bw_gbps"]),
                )
                est = {
                    "idx": int(index),
                    "tp_p": int(tp_p),
                    "tp_d": int(tp_d),
                    "td": int(td),
                }
                estimates.append(est)

                in_time = win_ns <= 0 or int(row["arrival_time_ns"]) <= t0_arrival + win_ns
                in_count = max_part <= 0 or pos < max_part
                eligible_for_partition.append(in_time and in_count)

                if sim_cache is not None and toks is not None and len(toks) > 0:
                    if block_size > 1:
                        plen = len(toks) // block_size * block_size
                    else:
                        plen = len(toks)
                    if plen > 0:
                        sim_cache.insert(toks[:plen])

            if balance_ok and estimates:
                est_pool = [
                    estimates[i]
                    for i in range(len(estimates))
                    if eligible_for_partition[i]
                ]
                n_pool = len(est_pool)
                n_all = len(estimates)
                sum_tp = sum(int(e["tp_p"]) for e in est_pool)
                sum_td = sum(int(e["td"]) for e in est_pool)
                on_decode_ids = partition_pd_by_intensity(est_pool) if est_pool else set()
                # WARNING so messages appear with default --log-level WARNING
                self.logger.warning(
                    "PD balance: partition pool %d/%d requests (window_ns=%s, max_partition_req=%s, "
                    "first_arrival_ns=%d); sums over pool only: sum(tp_p)=%d ns, sum(td_est)=%d ns. "
                    "Greedy runs while sum(td)<sum(tp_p) within pool. All %d requests still scanned in "
                    "arrival order for prefix simulation.",
                    n_pool,
                    n_all,
                    win_ns if win_ns > 0 else "0(all)",
                    max_part if max_part > 0 else "0(all)",
                    t0_arrival,
                    sum_tp,
                    sum_td,
                    n_all,
                )
                if n_pool == 0:
                    self.logger.warning(
                        "PD balance: empty partition pool (check --pd-balance-window-ns / "
                        "--pd-balance-max-partition-requests); no decode-side prefill assignments."
                    )
                if est_pool and sum_td >= sum_tp and len(on_decode_ids) == 0:
                    self.logger.warning(
                        "PD balance: 0 redirects in pool (sum(td_est) >= sum(tp_p)); routing same as "
                        "without --enable-pd-balance for pool members. Use --log-level INFO for more."
                    )
                if n_pool < n_all:
                    self.logger.warning(
                        "PD balance: %d requests outside pool are always prefill-on-P (not in greedy).",
                        n_all - n_pool,
                    )
                self.logger.warning(
                    "PD balance: %d/%d pool init requests assigned to decode-side prefill "
                    "(%d total loaded)",
                    len(on_decode_ids),
                    n_pool,
                    n_all,
                )
                for index, row in sorted_rows:
                    decode_slot = self.routing_fn(self.decode_rr_counter, self.decode_instances)
                    prefill_slot = self.routing_fn(self.prefill_rr_counter, self.prefill_instances)

                    if int(index) in on_decode_ids:
                        dec = self.decode_schedulers[decode_slot]
                        req_list = self._build_request_list(
                            row,
                            index,
                            dec.instance_id,
                            enable_prefix_caching,
                            enable_cacheblend,
                        )
                        dec.add_decode(Request(*req_list, is_init=is_init))
                        self.decode_rr_counter += 1
                    else:
                        pre = self.prefill_schedulers[prefill_slot]
                        req_list = self._build_request_list(
                            row,
                            index,
                            pre.instance_id,
                            enable_prefix_caching,
                            enable_cacheblend,
                        )
                        pre.add_request(req_list, is_init=is_init)
                        self.prefill_rr_counter += 1
                placed_by_balance = True
            else:
                if not balance_ok:
                    self.logger.warning(
                        "PD balance skipped (MoE or missing perf data); using default prefill routing"
                    )

        if not placed_by_balance:
            for i, (index, row) in enumerate(rows):
                if i == 0:
                    arrival_time_ns = int(row["arrival_time_ns"])
                    for scheduler in self.schedulers:
                        scheduler.first_arrival_time = arrival_time_ns

                instance_id = self.routing_fn(self.prefill_rr_counter, self.prefill_instances)
                if instance_id < 0 or instance_id >= self.prefill_instances:
                    raise ValueError(f"Invalid instance_id {instance_id}")

                req_list = self._build_request_list(
                    row,
                    index,
                    self.prefill_schedulers[instance_id].instance_id,
                    enable_prefix_caching,
                    enable_cacheblend,
                )
                self.prefill_schedulers[instance_id].add_request(req_list, is_init=is_init)
                self.prefill_rr_counter += 1

        for scheduler in self.schedulers:
            self.logger.info(
                "Added %d requests to scheduler[%d] (%s type) ",
                len(scheduler.request),
                scheduler.instance_id,
                scheduler.pd_type
            )
        return
