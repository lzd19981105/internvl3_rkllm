# main.py
import base64
import io
import json
from typing import List, Union, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from PIL import Image
import numpy as np
import cv2
import ctypes
import sys
import threading
import time
import os
import subprocess
import resource
import argparse
from rknn import RKNN

# PROMPT_TEXT_PREFIX = "<|im_start|>system You are a helpful assistant. <|im_end|> <|im_start|>user"
# PROMPT_TEXT_POSTFIX = "<|im_end|><|im_start|>assistant"

# Set the dynamic library path
rkllm_lib = ctypes.CDLL('lib/librkllmrt.so')

# Define the structures from the library
RKLLM_Handle_t = ctypes.c_void_p
userdata = ctypes.c_void_p(None)

LLMCallState = ctypes.c_int
LLMCallState.RKLLM_RUN_NORMAL  = 0
LLMCallState.RKLLM_RUN_WAITING  = 1
LLMCallState.RKLLM_RUN_FINISH  = 2
LLMCallState.RKLLM_RUN_ERROR   = 3

RKLLMInputType = ctypes.c_int
RKLLMInputType.RKLLM_INPUT_PROMPT      = 0
RKLLMInputType.RKLLM_INPUT_TOKEN       = 1
RKLLMInputType.RKLLM_INPUT_EMBED       = 2
RKLLMInputType.RKLLM_INPUT_MULTIMODAL  = 3

RKLLMInferMode = ctypes.c_int
RKLLMInferMode.RKLLM_INFER_GENERATE = 0
RKLLMInferMode.RKLLM_INFER_GET_LAST_HIDDEN_LAYER = 1
RKLLMInferMode.RKLLM_INFER_GET_LOGITS = 2

class RKLLMExtendParam(ctypes.Structure):
    _fields_ = [
        ("base_domain_id", ctypes.c_int32),
        ("embed_flash", ctypes.c_int8),
        ("enabled_cpus_num", ctypes.c_int8),
        ("enabled_cpus_mask", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint8),
        ("use_cross_attn", ctypes.c_int8),
        ("reserved", ctypes.c_uint8 * 104)
    ]

class RKLLMParam(ctypes.Structure):
    _fields_ = [
        ("model_path", ctypes.c_char_p),
        ("max_context_len", ctypes.c_int32),
        ("max_new_tokens", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("n_keep", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("mirostat", ctypes.c_int32),
        ("mirostat_tau", ctypes.c_float),
        ("mirostat_eta", ctypes.c_float),
        ("skip_special_token", ctypes.c_bool),
        ("is_async", ctypes.c_bool),
        ("img_start", ctypes.c_char_p),
        ("img_end", ctypes.c_char_p),
        ("img_content", ctypes.c_char_p),
        ("extend_param", RKLLMExtendParam),
    ]

class RKLLMLoraAdapter(ctypes.Structure):
    _fields_ = [
        ("lora_adapter_path", ctypes.c_char_p),
        ("lora_adapter_name", ctypes.c_char_p),
        ("scale", ctypes.c_float)
    ]

class RKLLMEmbedInput(ctypes.Structure):
    _fields_ = [
        ("embed", ctypes.POINTER(ctypes.c_float)),
        ("n_tokens", ctypes.c_size_t)
    ]

class RKLLMTokenInput(ctypes.Structure):
    _fields_ = [
        ("input_ids", ctypes.POINTER(ctypes.c_int32)),
        ("n_tokens", ctypes.c_size_t)
    ]

class RKLLMMultiModalInput(ctypes.Structure):
    _fields_ = [
        ("prompt", ctypes.c_char_p),
        ("image_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_image_tokens", ctypes.c_size_t),
        ("n_image", ctypes.c_size_t),
        ("image_width", ctypes.c_size_t),
        ("image_height", ctypes.c_size_t)
    ]

class RKLLMInputUnion(ctypes.Union):
    _fields_ = [
        ("prompt_input", ctypes.c_char_p),
        ("embed_input", RKLLMEmbedInput),
        ("token_input", RKLLMTokenInput),
        ("multimodal_input", RKLLMMultiModalInput)
    ]

class RKLLMInput(ctypes.Structure):
    _fields_ = [
        ("role", ctypes.c_char_p),
        ("enable_thinking", ctypes.c_bool),
        ("input_type", RKLLMInputType),
        ("input_data", RKLLMInputUnion)
    ]

class RKLLMLoraParam(ctypes.Structure):
    _fields_ = [
        ("lora_adapter_name", ctypes.c_char_p)
    ]

class RKLLMPromptCacheParam(ctypes.Structure):
    _fields_ = [
        ("save_prompt_cache", ctypes.c_int),
        ("prompt_cache_path", ctypes.c_char_p)
    ]

class RKLLMInferParam(ctypes.Structure):
    _fields_ = [
        ("mode", RKLLMInferMode),
        ("lora_params", ctypes.POINTER(RKLLMLoraParam)),
        ("prompt_cache_params", ctypes.POINTER(RKLLMPromptCacheParam)),
        ("keep_history", ctypes.c_int)
    ]

class RKLLMResultLastHiddenLayer(ctypes.Structure):
    _fields_ = [
        ("hidden_states", ctypes.POINTER(ctypes.c_float)),
        ("embd_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int)
    ]

class RKLLMResultLogits(ctypes.Structure):
    _fields_ = [
        ("logits", ctypes.POINTER(ctypes.c_float)),
        ("vocab_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int)
    ]

class RKLLMPerfStat(ctypes.Structure):
    _fields_ = [
        ("prefill_time_ms", ctypes.c_float),
        ("prefill_tokens", ctypes.c_int),
        ("generate_time_ms", ctypes.c_float),
        ("generate_tokens", ctypes.c_int),
        ("memory_usage_mb", ctypes.c_float)
    ]

class RKLLMResult(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("token_id", ctypes.c_int),
        ("last_hidden_layer", RKLLMResultLastHiddenLayer),
        ("logits", RKLLMResultLogits),
        ("perf", RKLLMPerfStat)
    ]

# --- 保留你原有的 RKLLM 类定义（从 import ctypes 到 class RKLLM）---
# （此处省略，直接复用你上面的 RKLLM 类）
# 注意：确保 RKLLM 类中的 run 方法能接受 Base64 图像或 PIL 图像

app = FastAPI(title="RKLLM Vision API", version="1.0")

# 全局模型实例（单例）
rkllm_model = None

# ------------------ OpenAI-Compatible Models ------------------

class MessageContentText(BaseModel):
    type: str = "text"
    text: str

class ImageURL(BaseModel):
    url: str  # 支持 data:image/... 或 http(s)://

class MessageContentImage(BaseModel):
    type: str = "image_url"
    image_url: ImageURL

MessageContent = Union[MessageContentText, MessageContentImage]

class ChatMessage(BaseModel):
    role: str
    content: Union[str, List[MessageContent]]

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    stream: Optional[bool] = False
    max_tokens: Optional[int] = 4096
    temperature: Optional[float] = 0.8
    top_p: Optional[float] = 0.9

# ------------------ Helper Functions ------------------

def extract_text_and_image(messages: List[ChatMessage]):
    """从 messages 中提取最后一个 user 消息的文本和图像"""
    for msg in reversed(messages):
        if msg.role == "user":
            if isinstance(msg.content, str):
                return msg.content, None
            elif isinstance(msg.content, list):
                text = ""
                image_base64 = []
                for item in msg.content:
                    if item.type == "text":
                        text = item.text
                    elif item.type == "image_url":
                        url = item.image_url.url
                        if url.startswith("data:image"):
                            # 提取 base64 部分
                            header, b64data = url.split(",", 1)
                            image_base64.append(b64data)
                        else:
                            raise HTTPException(status_code=400, detail="Only base64 images supported")
                return text, image_base64
    return "", None

def base64_to_cv2_img(b64_str: str):
    """将 base64 字符串转为 OpenCV 图像 (numpy array)"""
    img_data = base64.b64decode(b64_str)
    np_arr = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return img

# ------------------ Global State for Streaming ------------------

class StreamState:
    def __init__(self):
        self.text = []
        self.state = -1  # -1: init, 0: running, 2: finish, 3: error
        self.lock = threading.Lock()

    def append(self, token: str):
        with self.lock:
            self.text.append(token)

    def get_and_clear(self):
        with self.lock:
            tokens = self.text[:]
            self.text.clear()
            return tokens

    def is_finished(self):
        return self.state == 2

    def set_state(self, state: int):
        self.state = state

# 替换原来的全局变量
global_stream_state = StreamState()

# 修改 RKLLM.callback_impl 使用新的 global_stream_state
def callback_impl(result, userdata, state):
    global global_stream_state
    if state == LLMCallState.RKLLM_RUN_FINISH:  # RKLLM_RUN_FINISH
        global_stream_state.set_state(LLMCallState.RKLLM_RUN_FINISH)
    elif state == LLMCallState.RKLLM_RUN_ERROR:  # RKLLM_RUN_ERROR
        global_stream_state.set_state(LLMCallState.RKLLM_RUN_ERROR)
    elif state == LLMCallState.RKLLM_RUN_NORMAL:  # RKLLM_RUN_NORMAL
        global_stream_state.set_state(LLMCallState.RKLLM_RUN_NORMAL)
        decoded = result.contents.text.decode('utf-8')
        global_stream_state.append(decoded)
    return 0

# 重新绑定 callback（需在 RKLLM 初始化前设置）
callback_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(RKLLMResult), ctypes.c_void_p, ctypes.c_int)
callback = callback_type(callback_impl)


# Define the RKLLM class, which includes initialization, inference, and release operations for the RKLLM model in the dynamic library
class RKLLM(object):
    def __init__(self, model_path, lora_model_path = None, prompt_cache_path = None, platform = "rk3588"):
        rkllm_param = RKLLMParam()
        rkllm_param.model_path = bytes(model_path, 'utf-8')

        rkllm_param.max_context_len = 4096
        rkllm_param.max_new_tokens = 4096
        rkllm_param.skip_special_token = True
        rkllm_param.n_keep = -1
        rkllm_param.top_k = 1
        rkllm_param.top_p = 0.9
        rkllm_param.temperature = 0.8
        rkllm_param.repeat_penalty = 1.1
        rkllm_param.frequency_penalty = 0.0
        rkllm_param.presence_penalty = 0.0

        rkllm_param.mirostat = 0
        rkllm_param.mirostat_tau = 5.0
        rkllm_param.mirostat_eta = 0.1

        rkllm_param.is_async = False

        rkllm_param.img_start = "".encode('utf-8')
        rkllm_param.img_end = "".encode('utf-8')
        rkllm_param.img_content = "".encode('utf-8')

        rkllm_param.extend_param.base_domain_id = 0
        rkllm_param.extend_param.embed_flash = 1
        rkllm_param.extend_param.n_batch = 1
        rkllm_param.extend_param.use_cross_attn = 0
        rkllm_param.extend_param.enabled_cpus_num = 4
        if platform.lower() in ["rk3576", "rk3588"]:
            rkllm_param.extend_param.enabled_cpus_mask = (1 << 4)|(1 << 5)|(1 << 6)|(1 << 7)
        else:
            rkllm_param.extend_param.enabled_cpus_mask = (1 << 0)|(1 << 1)|(1 << 2)|(1 << 3)
        self.handle = RKLLM_Handle_t()

        self.rkllm_init = rkllm_lib.rkllm_init
        self.rkllm_init.argtypes = [ctypes.POINTER(RKLLM_Handle_t), ctypes.POINTER(RKLLMParam), callback_type]
        self.rkllm_init.restype = ctypes.c_int
        ret = self.rkllm_init(ctypes.byref(self.handle), ctypes.byref(rkllm_param), callback)
        if (ret != 0):
            print("\nrkllm init failed\n")
            exit(0)
        else:
            print("\nrkllm init success!\n")
        self.rkllm_run = rkllm_lib.rkllm_run
        self.rkllm_run.argtypes = [RKLLM_Handle_t, ctypes.POINTER(RKLLMInput), ctypes.POINTER(RKLLMInferParam), ctypes.c_void_p]
        self.rkllm_run.restype = ctypes.c_int

        self.set_chat_template = rkllm_lib.rkllm_set_chat_template
        self.set_chat_template.argtypes = [RKLLM_Handle_t, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        self.set_chat_template.restype = ctypes.c_int
        
        system_prompt = "<|im_start|>system You are a helpful assistant. <|im_end|>"
        prompt_prefix = "<|im_start|>user"
        prompt_postfix = "<|im_end|><|im_start|>assistant"
        # self.set_chat_template(self.handle, ctypes.c_char_p(system_prompt.encode('utf-8')), ctypes.c_char_p(prompt_prefix.encode('utf-8')), ctypes.c_char_p(prompt_postfix.encode('utf-8')))

        self.rkllm_destroy = rkllm_lib.rkllm_destroy
        self.rkllm_destroy.argtypes = [RKLLM_Handle_t]
        self.rkllm_destroy.restype = ctypes.c_int

        rkllm_lora_params = None
        if lora_model_path:
            lora_adapter_name = "test"
            lora_adapter = RKLLMLoraAdapter()
            ctypes.memset(ctypes.byref(lora_adapter), 0, ctypes.sizeof(RKLLMLoraAdapter))
            lora_adapter.lora_adapter_path = ctypes.c_char_p((lora_model_path).encode('utf-8'))
            lora_adapter.lora_adapter_name = ctypes.c_char_p((lora_adapter_name).encode('utf-8'))
            lora_adapter.scale = 1.0

            rkllm_load_lora = rkllm_lib.rkllm_load_lora
            rkllm_load_lora.argtypes = [RKLLM_Handle_t, ctypes.POINTER(RKLLMLoraAdapter)]
            rkllm_load_lora.restype = ctypes.c_int
            rkllm_load_lora(self.handle, ctypes.byref(lora_adapter))
            rkllm_lora_params = RKLLMLoraParam()
            rkllm_lora_params.lora_adapter_name = ctypes.c_char_p((lora_adapter_name).encode('utf-8'))
        
        self.rkllm_infer_params = RKLLMInferParam()
        ctypes.memset(ctypes.byref(self.rkllm_infer_params), 0, ctypes.sizeof(RKLLMInferParam))
        self.rkllm_infer_params.mode = RKLLMInferMode.RKLLM_INFER_GENERATE
        self.rkllm_infer_params.lora_params = ctypes.pointer(rkllm_lora_params) if rkllm_lora_params else None
        self.rkllm_infer_params.keep_history = 0

        self.prompt_cache_path = None
        if prompt_cache_path:
            self.prompt_cache_path = prompt_cache_path

            rkllm_load_prompt_cache = rkllm_lib.rkllm_load_prompt_cache
            rkllm_load_prompt_cache.argtypes = [RKLLM_Handle_t, ctypes.c_char_p]
            rkllm_load_prompt_cache.restype = ctypes.c_int
            rkllm_load_prompt_cache(self.handle, ctypes.c_char_p((prompt_cache_path).encode('utf-8')))
    
    def init_rknn(self, encoder_model_path, height=448, width=448):
        self.vision_encoder = RKNN(model_path=encoder_model_path, height=height, width=width)

    def run(self, *param):
        rkllm_input = RKLLMInput()
        prompt_input, image_base64, image_width, image_height, num_images = param
        if num_images>0:
            image_embed = self.vision_encoder.infer(image_base64)
            # image_embed = self.vision_encoder.infer_internvl3(image_base64)

            n_image_tokens = image_embed.shape[1]
            rkllm_input.input_type = RKLLMInputType.RKLLM_INPUT_MULTIMODAL
            rkllm_input.role = ctypes.c_char_p(b"user")
            rkllm_input.enable_thinking = ctypes.c_bool(False)

            rkllm_input.input_data.multimodal_input.prompt = prompt_input.encode("utf-8")
            arr = image_embed.flatten().astype(np.float32)
            rkllm_input.input_data.multimodal_input.image_embed = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            rkllm_input.input_data.multimodal_input.n_image_tokens = ctypes.c_size_t(n_image_tokens)
            rkllm_input.input_data.multimodal_input.n_image = ctypes.c_size_t(num_images)
            rkllm_input.input_data.multimodal_input.image_width = ctypes.c_size_t(image_width)
            rkllm_input.input_data.multimodal_input.image_height = ctypes.c_size_t(image_height)
        else:
            rkllm_input.enable_thinking=ctypes.c_bool(False)
            rkllm_input.role = ctypes.c_char_p(b"user")
            rkllm_input.input_type = RKLLMInputType.RKLLM_INPUT_PROMPT
            rkllm_input.input_data.prompt_input = ctypes.c_char_p(prompt_input.encode('utf-8'))


        self.rkllm_run(self.handle, ctypes.byref(rkllm_input), ctypes.byref(self.rkllm_infer_params), None)
        return

    def release(self):
        self.rkllm_destroy(self.handle)

# ------------------ FastAPI Endpoints ------------------

@app.on_event("startup")
async def startup_event():
    global rkllm_model
    # 这里需要从环境变量或配置中获取模型路径
    vision_encoder_path = os.getenv("VISION_ENCODER_PATH","internvl3-1b_vision_rk3588.rknn")
    rkllm_model_path = os.getenv("RKLLM_MODEL_PATH","internvl3-1b_w8a8_rk3588_with_calib.rkllm")
    platform = os.getenv("TARGET_PLATFORM", "rk3588")

    if not vision_encoder_path or not rkllm_model_path:
        raise RuntimeError("Please set VISION_ENCODER_PATH and RKLLM_MODEL_PATH")

    print("Initializing RKLLM model...")
    rkllm_model = RKLLM(rkllm_model_path, platform=platform)
    rkllm_model.init_rknn(vision_encoder_path, 448, 448)
    print("RKLLM model ready.")

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    global global_stream_state

    # 重置状态
    global_stream_state = StreamState()

    user_text, image_b64 = extract_text_and_image(request.messages)

    # 准备图像
    image_input = None
    if image_b64:
        # 可选：将 base64 转为 cv2 图像（根据 RKNN 接口需求）
        # 注意：你的 RKLLM.run 期望 image_base64 是什么格式？
        # 假设它接受 base64 字符串（或 cv2 图像）
        image_input = image_b64  # 或 base64_to_cv2_img(image_b64)

    # 启动推理线程
    def run_inference():
        try:
            rkllm_model.run(
                "<image>" + user_text if image_b64!=[] else user_text,
                image_input,
                448,
                448,
                len(image_b64) if image_b64!=[] else 0,
            )
        except Exception as e:
            print(f"Inference error: {e}")
            global_stream_state.set_state(3)

    thread = threading.Thread(target=run_inference)
    thread.start()

    if request.stream:
        return StreamingResponse(stream_generator(), media_type="text/plain")
    else:
        # 等待完成
        while not global_stream_state.is_finished() and global_stream_state.state != 3:
            time.sleep(0.1)
        full_text = "".join(global_stream_state.text)
        return {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": full_text},
                "finish_reason": "stop"
            }]
        }

async def stream_generator():
    """SSE 流式响应（简化版，非标准 OpenAI SSE 格式）"""
    while True:
        tokens = global_stream_state.get_and_clear()
        for token in tokens:
            # 标准 OpenAI SSE 应该是 data: {...}\n\n
            # 这里简化为纯文本流
            yield token
        if global_stream_state.is_finished():
            break
        await asyncio.sleep(0.01)

    # 最后发送结束标记（可选）
    yield "[DONE]"

# ------------------ 启动命令 ------------------
# uvicorn fastapi_server:app --host 0.0.0.0 --port 8000