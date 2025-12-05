DOUBLE_STREAM = None
NEW_STREAM = None
CURRENT_EVENT = None
NEW_EVENT = None

def init_double_stream(double_stream):
    if double_stream:
        global DOUBLE_STREAM, NEW_STREAM, CURRENT_EVENT, NEW_EVENT
        DOUBLE_STREAM = True
        NEW_STREAM = torch.npu.Stream()
        CURRENT_EVENT = torch.npu.Event()
        NEW_EVENT = torch.npu.Event()


def get_double_stream():
    if DOUBLE_STREAM is not True:
        init_double_stream(true)
    return DOUBLE_STREAM, NEW_STREAM, CURRENT_EVENT, NEW_EVENT