import os

# Tải model qua HTTP thường thay vì máy chủ Xet (cas-server.xethub.hf.co).
# Nhiều mạng công ty hoặc VPN chặn Xet, gây lỗi 403 rồi báo "Can't load the model".
# Phải đặt trước khi huggingface_hub được import. Muốn bật lại Xet: HF_HUB_DISABLE_XET=0
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# macOS: faiss và torch mỗi bên mang một bản OpenMP riêng; để nhiều luồng thì Python bị
# "segmentation fault" lúc Qwen sinh chữ. Một luồng vẫn nhanh: Qwen 0.5B trả lời dưới 1 giây trên Mac M.
os.environ.setdefault("OMP_NUM_THREADS", "1")
