import csv
import inspect
import os
import time
from functools import wraps


def timer(output_csv=None):
    def timer_decorator(f):
        @wraps(f)
        def timer_wrapper(*args, **kwargs):
            process_start_time = time.process_time()
            start_time = time.perf_counter()

            result = f(*args, **kwargs)

            process_end_time = time.process_time()
            end_time = time.perf_counter()

            process_total_time = process_end_time - process_start_time
            total_time = end_time - start_time

            p_m, p_s = divmod(process_total_time, 60)
            p_h, p_m = divmod(p_m, 60)

            m, s = divmod(total_time, 60)
            h, m = divmod(m, 60)

            print(f'Function {f.__name__} cpu time: '
                  f'{p_h:.0f} hours {p_m:.0f} mins {p_s:.2f} seconds '
                  f'(total time: {process_total_time:.4f} seconds)')

            print(f'Function {f.__name__}: '
                  f'{h:.0f} hours {m:.0f} mins {s:.2f} seconds '
                  f'(total time: {total_time:.2f} seconds)')

            if output_csv:
                file_abs_dir = os.path.dirname(inspect.getfile(f))
                output_csv_path = os.path.join(file_abs_dir, output_csv)
                input_dict = vars(args[0])
                del input_dict["which"]

                keys_list = list(input_dict.keys())

                values_list = list(input_dict.values())
                values_list = [time.strftime("%Y-%m-%d %H:%M:%S"),
                               f.__name__,
                               total_time,
                               process_total_time] + values_list
                values_list = [str(value) for value in values_list]

                if not os.path.exists(output_csv_path):
                    with open(output_csv_path, mode='a', newline='') as csv_file:
                        writer = csv.writer(csv_file)
                        writer.writerow(["timestamp",
                                         "function_name",
                                         "wall_time_seconds",
                                         "cpu_time_seconds",
                                         *keys_list])

                with open(output_csv_path, mode='a', newline='') as csv_file:
                    writer = csv.writer(csv_file)
                    writer.writerow(values_list)

            return result
        return timer_wrapper
    return timer_decorator
