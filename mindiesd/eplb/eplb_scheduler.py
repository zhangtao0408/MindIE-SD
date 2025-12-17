from multiprocessing.managers import BaseManager
import threading
import queue
import time
import random
import argparse

from .task_transfer import UpdateTaskEmitter
from .greedy_algorithm import eplb_greedy

import multiprocessing
AUTH_KEY = b'secret_key'
multiprocessing.current_process().authkey = AUTH_KEY

upload_queues = {}
instruction_queues = {}

class ScheduleManager(BaseManager):
    pass

ScheduleManager.register('get_upload_queues', callable=lambda rank: upload_queues[rank])
ScheduleManager.register('get_instruction_queues', callable=lambda rank: instruction_queues[rank])

def get_args():
    parser = argparse.ArgumentParser(description="EPLB scheduler")
    parser.add_argument("--world_size", type=int, default=8)
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=50001)
    parser.add_argument("--expert_num", type=int, default=32)
    parser.add_argument("--block_num", type=int, default=30)
    parser.add_argument("--max_move", type=int, default=5)
    parser.add_argument("--redundant", type=int, default=0)
    parser.add_argument("--mode", type=str, default="A2A")

    return parser.parse_args()

def start_manager_server(addr):
    manager = ScheduleManager(address=addr, authkey=AUTH_KEY)
    server = manager.get_server()
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

def get_manager_client(addr):
    manager = ScheduleManager(address=addr, authkey=AUTH_KEY)
    return manager

def run_scheduler(args):
    world_size = args.world_size
    server_addr = (args.host, args.port)
    redundant = args.redundant
    experts_set = set(range(args.expert_num))
    experts_per_rank = args.expert_num // world_size

    num_moe_layers = args.block_num
    load_report_buffer = {idx: {} for idx in range(num_moe_layers)}
    local_expert_buffer = {idx: {} for idx in range(num_moe_layers)}

    count = 0

    global upload_queues, instruction_queues
    # 队列
    for rank in range(world_size):
        upload_queues[rank] = queue.Queue()
        instruction_queues[rank] = queue.Queue()

    start_manager_server(server_addr)

    print("[Scheduler] starting moniter")

    while True:
        try:
            all_queues_empty = True
            for rank in range(world_size):
                try:
                    report = upload_queues[rank].get_nowait() 
                    
                    layer_idx = report['moe_layer_idx']
                    load_data = report['load']
                    local_expert_list = report['local_expert_list']

                    if args.mode == "EX" and redundant > 0 and len(local_expert_list) != (experts_per_rank + redundant):
                        random_range = list(experts_set - set(local_expert_list))
                        redundant_expert = random.sample(random_range, redundant)
                        local_expert_list = local_expert_list + redundant_expert

                    load_report_buffer[layer_idx][rank] = load_data
                    local_expert_buffer[layer_idx][rank] = local_expert_list
                    emitter = UpdateTaskEmitter(instruction_queues, layer_idx)

                    all_queues_empty = False

                    if len(load_report_buffer[layer_idx]) == world_size:

                        responses = load_report_buffer[layer_idx]
                        expert_dict = local_expert_buffer[layer_idx]
                        expert_dict = dict(sorted(expert_dict.items()))
                        load_report_buffer[layer_idx] = {} 
                        local_expert_buffer[layer_idx] = {}

                        print("[greedy] eplb greedy compute")
                        update, device_indices_list, local_expert_indices_list, local_expert_list, expert_trans_tensor = eplb_greedy(
                            responses, args.mode, expert_dict, world_size, args.expert_num, args.max_move, redundant)

                        if not update:
                            continue

                        emitter.update_emit_task(device_indices_list, local_expert_indices_list, local_expert_list, expert_trans_tensor, world_size)
                        count += 1
                        print(f"[Scheduler] layer_{layer_idx} layout has computed.")   
                except queue.Empty:
                    pass
            
            if all_queues_empty:
                time.sleep(0.1)

        except (KeyboardInterrupt, SystemExit):
            print("[Scheduler] exit sign!")
            break
        except Exception as e:
            print(f"[Scheduler] error : {e}")
            # break
            time.sleep(1)
    
    print(f"Already has update {count} times")
    print("[Scheduler] Scheduler cycle end.")

if __name__ == '__main__':
    args = get_args()
    run_scheduler(args)