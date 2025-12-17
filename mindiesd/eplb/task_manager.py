import threading
import torch_npu

from .eplb_scheduler import get_manager_client
from .task_payload import TaskType, TaskPayload
from .task_transfer import ProfileTaskEmitter
from .task_handler import handle_profile_task, handle_update_layout_task, handle_unknown_task

TASK_DISPATCHER = {
    TaskType.PROFILE: handle_profile_task,
    TaskType.UPDATE_LAYOUT: handle_update_layout_task,
}

def parse_module(module):
    dispatcher_list = []
    expert_load_collector_list = []
    for _, child in module.named_modules():
        if hasattr(child, 'dispatcher') and hasattr(child, 'expert_load_collector'):
            dispatcher_list.append(child.dispatcher)
            expert_load_collector_list.append(child.expert_load_collector)
    return dispatcher_list, expert_load_collector_list

def expert_info_transfer_pool(module, instruction_queue, upload_queue, device):
    dispatcher_list, expert_load_collector_list = parse_module(module)
    transfer_stream = torch_npu.npu.Stream(device)

    for idx, collector in enumerate(expert_load_collector_list):
        collector.emitter = ProfileTaskEmitter(
            instruction_queue,
            idx,
            collector.lb_interval
        )

    while True:
        instruction = instruction_queue.get()
        if instruction is None or instruction == 'exit':
            print(f"[ExpertInfoTransferPool] Get exit instruction")
            break
        if isinstance(instruction, TaskPayload):
            handler_function = TASK_DISPATCHER.get(instruction.task_type, handle_unknown_task)
            handler_function(instruction, upload_queue, expert_load_collector_list, dispatcher_list, transfer_stream)
        else:
            print(f"Unknown instruction: {instruction}")

def connect_to_schedule_manager(rank_in_group, ip, port):
    addr = (ip, port)
    manager = get_manager_client(addr)
    manager.connect()
    print(f"Connected to schedule manager, rank_in_group: {rank_in_group}")
    instruction_queue = manager.get_instruction_queues(rank=rank_in_group)
    upload_queue = manager.get_upload_queues(rank=rank_in_group)
    return instruction_queue, upload_queue

def construct_expert_info_transfer_pool(module, rank_in_group, device, ip, port):
    instruction_queue, upload_queue = connect_to_schedule_manager(rank_in_group, ip, port)
    if instruction_queue is None or upload_queue is None:
        return None, None
    worker = threading.Thread(target=expert_info_transfer_pool, args=(module, instruction_queue, upload_queue, device), daemon=True)
    worker.start()
    return worker, instruction_queue