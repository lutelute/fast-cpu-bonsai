# NUMA 最適化ガイド

## pws-160core の NUMA 構成

```
Socket 0: CPU 0-19, 80-99   (20C/40T) + L3 50MB
Socket 1: CPU 20-39, 100-119 (20C/40T) + L3 50MB
Socket 2: CPU 40-59, 120-139 (20C/40T) + L3 50MB
Socket 3: CPU 60-79, 140-159 (20C/40T) + L3 50MB
Total:    252 GB RAM (4 x 64GB per socket)
```

## 現状の実験結果 (2026-04-05)

| 設定 | Prompt (t/s) | Gen (t/s) |
|------|---:|---:|
| 80スレッド (default) | 37 | 2 |
| 80スレッド + `--numa distribute` | 37 | 2 |
| 20スレッド + `numactl --cpunodebind=0 --membind=0` | 20 | 1.5 |

**観察**: NUMA最適化の効果が限定的。ボトルネックはメモリ帯域ではなくカーネルの実装。

## 今後のチューニング方針

### 1. メモリバインド
```bash
# モデルを1ソケットのメモリに配置
numactl --membind=0 llama-cli -m model.gguf -t 20 -Cr 0-19
```

### 2. ソケットアフィニティ
```bash
# HT無し、物理コアのみ使用
llama-cli -m model.gguf -t 20 -Cr 0-19  # Socket 0のみ
```

### 3. マルチインスタンス
各ソケットで独立したllama-serverを起動し、ロードバランサーで分散:
```bash
# Socket 0
numactl --cpunodebind=0 --membind=0 llama-server -m model.gguf --port 8090 -t 20
# Socket 1
numactl --cpunodebind=1 --membind=1 llama-server -m model.gguf --port 8091 -t 20
# ... x4 sockets
```

## TODO

- [ ] ソケット別ベンチマーク (物理コア vs HT)
- [ ] `--cpu-strict` フラグの効果測定
- [ ] マルチインスタンス vs シングルインスタンスの比較
- [ ] メモリ帯域のボトルネック分析 (`perf stat`)
