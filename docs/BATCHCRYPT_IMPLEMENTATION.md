# BatchCrypt-style Paillier baseline

The `--algorithm paillier --use_threshold False --isBatch True` path uses
centralized Paillier key generation and server-side decryption. Clients receive
the public key, quantize and pack their updates, and encrypt each packed value.
The server multiplies ciphertexts modulo `n²`, decrypts the aggregate, and
returns the decoded model update.

The implementation is in `encryption/paillier.py`, `encryption/quantize.py`,
`client.py`, and `server.py`. Packing reserves headroom for the configured
number of clients. The server holds the complete private key in this baseline.

```bash
python main.py --dataset MNIST --n_clients 8 --epochs 50   --algorithm paillier --enc True --use_threshold False   --isBatch True --enc_batch_size 4096 --quan_bits 16 --cuda False
```
