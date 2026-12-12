"""Create the local verifier for the experimental settings. Never store the password."""
from getpass import getpass
from hashlib import pbkdf2_hmac
from pathlib import Path
from secrets import token_bytes
import sys


def configure(password: str):
    if not password or len(password.encode("utf-16-le")) > 512 or "\0" in password:
        raise ValueError("Use 1 to 256 UTF-16 units without a NUL character.")
    local = Path(__file__).resolve().parent.parent / ".local"
    local.mkdir(exist_ok=True)
    salt = token_bytes(16)
    digest = pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120000, dklen=32)
    with (local / "limits.bin").open("xb") as f:
        f.write(salt + digest)


if __name__ == "__main__":
    if not sys.stdin.isatty():
        raise SystemExit("Use an interactive terminal.")
    plain = getpass("调试模式密码：")
    if plain != getpass("再次输入密码："):
        raise SystemExit("两次密码不一致。")
    configure(plain)
    print("已生成本机调试模式校验文件。")
