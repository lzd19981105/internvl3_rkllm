# client.py
import base64
import requests
import json
import sys
import argparse

def image_to_base64(image_path: str) -> str:
    """将本地图片文件转为 base64 字符串（不含 data:image 前缀）"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def call_rkllm_vision_api(
    api_url: str = "http://localhost:8000/v1/chat/completions",
    image_paths: list = None,
    prompt: str = "Describe this image.",
    model: str = "rkllm-vision",
    stream: bool = False
):
    # 构建 content：先放文本，再依次放所有图片
    content = [{"type": "text", "text": prompt}]
    
    if image_paths:
        for img_path in image_paths:
            b64_str = image_to_base64(img_path)
            # 自动推断 MIME 类型（简单处理）
            mime_type = "jpeg"
            if img_path.lower().endswith(".png"):
                mime_type = "png"
            elif img_path.lower().endswith(".jpg") or img_path.lower().endswith(".jpeg"):
                mime_type = "jpeg"
            else:
                # 默认用 jpeg，或可报错
                pass
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/{mime_type};base64,{b64_str}"
                }
            })
    
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": content
            }
        ],
        "stream": stream
    }

    headers = {"Content-Type": "application/json"}

    try:
        response = requests.post(api_url, data=json.dumps(payload), headers=headers)
        response.raise_for_status()

        if stream:
            print("Streaming not implemented in this script yet.")
            return

        result = response.json()
        assistant_message = result["choices"][0]["message"]["content"]
        print("Assistant:", assistant_message)
        return assistant_message

    except requests.exceptions.RequestException as e:
        print(f"Error calling API: {e}")
        sys.exit(1)
    except KeyError as e:
        print(f"Unexpected API response format: {response.text}")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Call RKLLM Vision API with one or more images")
    parser.add_argument(
        "--image",
        type=str,
        action="append",  # 允许多次使用 --image
        help="Path to input image (can be used multiple times for multiple images)"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Describe these images.",
        help="Text prompt"
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://172.18.4.205:8000/v1/chat/completions",
        help="API endpoint"
    )
    args = parser.parse_args()

    call_rkllm_vision_api(
        api_url=args.url,
        image_paths=args.image,  # 这是一个列表
        prompt=args.prompt
    )