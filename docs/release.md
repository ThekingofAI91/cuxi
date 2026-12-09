# 预发布演练

## 启动

在干净的 Linux 环境运行。通过 RELEASE_IMAGE 指定带提交号的镜像标签，构建后记录镜像 ID，备份和恢复时使用这个不可变标识。Compose 默认以单 worker 运行，启用生产鉴权、HTTPS Cookie 和每日模型预算，长期记忆关闭。

准备服务器 .env、同版本的授权 Chroma 库和专用内测账号。挂载目录需要允许容器内 appuser 写入。READINESS_COLLECTIONS 应列出这次开放的公共 collection。/health 检查进程，/ready 检查非空索引和一次向量召回。

~~~
export RELEASE_IMAGE=chuxi:"$(git rev-parse --short HEAD)"
docker compose build
docker compose up -d --no-build
docker image inspect --format '{{.Id}}' "$RELEASE_IMAGE"
~~~

HTTPS 由 nginx 终止。使用证书对应的域名，将应用端口留在本机回环。反代的 SSE 配置如下。

~~~nginx
location / {
    proxy_pass http://127.0.0.1:8000;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $remote_addr;
    proxy_set_header X-Forwarded-Proto https;
    proxy_buffering off;
    proxy_cache off;
    proxy_read_timeout 180s;
}
~~~

## 功能与容量

将内测账号密码传入 CHUXI_PROBE_PASSWORD。设置 CHUXI_PROBE_ADMIN_TOKEN 后，探针可同时读取每日 token、usage 覆盖率及费用。先使用一个客户端，再逐级提高并发数。探针会真实调用模型。

~~~
python scripts/release_probe.py "$STAGING_HTTPS" --account "$PROBE_ACCOUNT" --roundtable
python scripts/release_probe.py "$STAGING_HTTPS" --account "$PROBE_ACCOUNT" --concurrency 4
~~~

探针记录首字延迟、完成率、超时和 429，并主动断开一对一和争鸣 SSE，验证按轮次恢复和点将续接。账本按 UTC 日预留额度，网关返回 usage 时按实际 token 入账，缺失时保留估算额度。运维接口使用 X-Admin-Token。

## 备份与恢复

停服后备份。SQLite 使用 backup API，Chroma 二进制索引随同一版本的 SQLite 保存。恢复先写入独立目录，并核对镜像 ID 和文件 SHA-256。把恢复目录挂载到同一镜像，通过 /ready 和探针复测后再切换原有部署。按部署政策限制备份访问和保存时间。

~~~
docker compose stop app
python scripts/release_backup.py backup . "$BACKUP_DIR" --release "$IMAGE_ID"
docker compose start app
python scripts/release_backup.py restore "$BACKUP_DIR" "$RESTORE_ROOT" --release "$IMAGE_ID"
~~~

## 素材核对

运行 python scripts/check_release_assets.py 逐项列出部署目录中的媒体文件和公共向量库来源。使用 --rights 传入已经核对的记录，每项包含 source、basis 和 scope。缺记录的项目显示 pending，校验模式返回失败。现代译本、注疏、摘录、人物形象和图片分别记录。多个译本使用同名来源时，先在向量库 metadata 中注明具体版本。仓库的 frontend/assets/landing/OFL.txt 可作为对应字体的核对材料。
