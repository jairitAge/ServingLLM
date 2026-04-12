import re
from collections import deque

from .logger import get_logger

class Controller():
    def __init__(self, total_num):
        self.end_dict = {}
        self.total_num = total_num
        self.logger = get_logger(self.__class__)
        for i in range(total_num):
            self.end_dict[i] = -1


    def read_wait(self, p):
        """Read stdout until a line contains 'Waiting' (or the non-exit check line).

        The simulator may print many lines per iteration (e.g. one line per NPU).  Storing
        every line in a list caused RSS to grow linearly with simulation time; main.py only
        needs the line immediately before the 'Waiting' line (see parse_output(out[-2])).
        """
        prev = ""
        while True:
            line = p.stdout.readline()
            if not line:
                self.logger.warning("read_wait: EOF before a Waiting line was seen")
                return ["", prev, ""]
            if "Waiting" in line or line == "Checking Non-Exited Systems ...\n":
                # Same shape as before: out[-2] is the iteration line, out[-1] is Waiting
                return ["", prev, line]
            prev = line

    def check_end(self, p):
        """Read until the penultimate line is the exit sentinel; avoid unbounded list growth."""
        tail = deque(maxlen=8192)
        exit_lines = ("All Request Has Been Exited\n", "ERROR: Some Requests Remain\n")
        while True:
            line = p.stdout.readline()
            if not line:
                break
            tail.append(line)
            if len(tail) >= 2 and tail[-2] in exit_lines:
                break
        out = ["", ""] + list(tail)
        if len(out) >= 4:
            print(out[-4], end="")
        if len(out) >= 2:
            print(out[-2], end="")
        return out

    def write_flush(self, p, input):
        # For debugging
        # print(input)
        try:
            p.stdin.write(input + "\n")
            p.stdin.flush()
        except BrokenPipeError as e:
            raise RuntimeError(
                "Lost connection to ASTRA-Sim (stdin closed). The subprocess has likely exited."
            ) from e
        return

    def parse_output(self, output):
        pattern = r"sys\[(\d+)\] iteration (\d+) finished, (\d+) cycles, exposed communication (\d+) cycles."
        match = re.search(pattern, output)
        if match:
            sys = int(match.group(1))
            id = int(match.group(2))
            cycle = int(match.group(3))
            com_cycle = int(match.group(4))

            if self.end_dict[sys] != id:
                self.logger.info(
                    "NPU[%d] iteration %d finished, %d cycles, exposed communication %d cycles.",
                    sys,
                    id,
                    cycle,
                    com_cycle,
                )
                self.end_dict[sys] = id
            return {'sys': sys, 'id': id, 'cycle': cycle}
        return