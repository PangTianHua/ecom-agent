import base64
import hashlib
import hmac
import os
import struct

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes


class WeChatCryptoError(ValueError):
    """微信安全模式验签或 AES 加解密异常"""


class WeChatCrypto:
    """
    微信小店消息推送安全模式（AES-256-CBC + PKCS#7 32 字节填充）验签与解密工具。
    微信小店强制要求安全模式，提前内置此模块后，填好 .env 凭证即可直接对接真实回调。
    """

    BLOCK_SIZE = 32

    def __init__(self, token: str, encoding_aes_key: str, app_id: str = "") -> None:
        self.token = token
        self.app_id = app_id
        self.aes_key = b""
        if encoding_aes_key:
            if len(encoding_aes_key) != 43:
                raise WeChatCryptoError(
                    f"WECHAT_ENCODING_AES_KEY 长度应为 43 位，当前为 {len(encoding_aes_key)} 位，请检查是否漏复制了首尾字符"
                )
            key = base64.b64decode(encoding_aes_key + "=")
            if len(key) != 32:
                raise WeChatCryptoError("WECHAT_ENCODING_AES_KEY 解码后长度无效（应为 32 字节）")
            self.aes_key = key

    def verify_url_signature(self, signature: str, timestamp: str, nonce: str) -> bool:
        """GET URL 有效性校验（SHA1(sort(token, timestamp, nonce))）"""
        raw = "".join(sorted([self.token, timestamp, nonce]))
        expected = hashlib.sha1(raw.encode("utf-8")).hexdigest()
        return hmac.compare_digest(expected, signature or "")

    def verify_msg_signature(
        self, msg_signature: str, timestamp: str, nonce: str, encrypted: str
    ) -> bool:
        """POST 密文消息签名校验（SHA1(sort(token, timestamp, nonce, encrypt))）"""
        raw = "".join(sorted([self.token, timestamp, nonce, encrypted]))
        expected = hashlib.sha1(raw.encode("utf-8")).hexdigest()
        return hmac.compare_digest(expected, msg_signature or "")

    def decrypt(self, encrypted_b64: str) -> str:
        """解密微信推送的 Encrypt 字段，返回明文 JSON / XML 字符串"""
        if not self.aes_key:
            raise WeChatCryptoError("未配置 WECHAT_ENCODING_AES_KEY，无法解密安全模式消息")

        cipher = Cipher(algorithms.AES(self.aes_key), modes.CBC(self.aes_key[:16]))
        decryptor = cipher.decryptor()
        padded = decryptor.update(base64.b64decode(encrypted_b64)) + decryptor.finalize()

        # 去除微信 32 字节 PKCS#7 padding
        pad_len = padded[-1]
        if pad_len < 1 or pad_len > self.BLOCK_SIZE:
            raise WeChatCryptoError("AES 解密填充长度非法，请检查 EncodingAESKey 是否正确")
        plain = padded[:-pad_len]

        # 格式: 16 字节随机串 + 4 字节网络序长度 + 消息明文 + AppID
        msg_len = struct.unpack("!I", plain[16:20])[0]
        msg_bytes = plain[20 : 20 + msg_len]
        receive_id = plain[20 + msg_len :].decode("utf-8", errors="replace")

        if self.app_id and receive_id and receive_id != self.app_id:
            raise WeChatCryptoError(f"AppID 校验不匹配: 期望 {self.app_id}, 实际 {receive_id}")
        return msg_bytes.decode("utf-8")

    def encrypt(self, plaintext: str) -> str:
        """用于本地单元测试生成标准微信安全模式密文"""
        if not self.aes_key:
            raise WeChatCryptoError("未配置 WECHAT_ENCODING_AES_KEY")
        msg_bytes = plaintext.encode("utf-8")
        app_bytes = self.app_id.encode("utf-8")
        raw = os.urandom(16) + struct.pack("!I", len(msg_bytes)) + msg_bytes + app_bytes
        pad_len = self.BLOCK_SIZE - (len(raw) % self.BLOCK_SIZE)
        padded = raw + bytes([pad_len] * pad_len)

        cipher = Cipher(algorithms.AES(self.aes_key), modes.CBC(self.aes_key[:16]))
        encryptor = cipher.encryptor()
        encrypted = encryptor.update(padded) + encryptor.finalize()
        return base64.b64encode(encrypted).decode("utf-8")
