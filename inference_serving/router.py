import pandas as pd
import random
from time import time
from .logger import get_logger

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

    # generate request to each instance with routing policy
    def generate(self, path, enable_prefix_caching=False, enable_cacheblend=False, is_init=True):
        path = f'../{path}'
        # 新增调试代码
        import os
        print(f"读取的文件路径：{path}")
        print(f"文件是否存在：{os.path.exists(path)}")
        print(f"文件大小：{os.path.getsize(path) if os.path.exists(path) else 0} 字节")
        data = pd.read_json(path, lines=True)

        for index, row in data.iterrows():
            if index >= self.req_num:
                break
            input_length = int(row['input_toks'])
            output_length = int(row['input_toks']+row['output_toks'])
            arrival_time_ns = int(row['arrival_time_ns'])
            input_hash_ids = None
            output_hash_ids = None
            if enable_prefix_caching or enable_cacheblend:
                # using token ids as hash ids for simplicity
                # change this to add your own hash function
                input_hash_ids = row['input_tok_ids']
                output_hash_ids = row['output_tok_ids']
            blend_segments = None
            if enable_cacheblend and 'blend_segments' in row and row['blend_segments'] is not None:
                blend_segments = row['blend_segments']
            turn_in_session = 0
            if 'turn_in_session' in row and row['turn_in_session'] is not None:
                turn_in_session = int(row['turn_in_session'])

            if index == 0:
                # set first arrival time
                for scheduler in self.schedulers:
                    scheduler.first_arrival_time = arrival_time_ns
            
            instance_id = self.routing_fn(self.prefill_rr_counter, self.prefill_instances)
            # add only if instance id matches & add to only prefill schedulers
            if instance_id < 0 or instance_id >= self.prefill_instances:
                raise ValueError(f"Invalid instance_id {instance_id}")
            
            if enable_prefix_caching or enable_cacheblend:
                self.prefill_schedulers[instance_id].add_request(
                    [
                        index,
                        self.prefill_schedulers[instance_id].model,
                        input_length,
                        output_length,
                        arrival_time_ns,
                        instance_id,
                        input_hash_ids,
                        output_hash_ids,
                        blend_segments,
                        turn_in_session,
                    ],
                    is_init=is_init,
                )
            else:
                self.prefill_schedulers[instance_id].add_request([index, self.prefill_schedulers[instance_id].model, input_length, output_length, arrival_time_ns, instance_id], is_init=is_init)
            self.prefill_rr_counter += 1
        
        for scheduler in self.schedulers:
            self.logger.info(
                "Added %d requests to scheduler[%d] (%s type) ",
                len(scheduler.request),
                scheduler.instance_id,
                scheduler.pd_type
            )
        return
