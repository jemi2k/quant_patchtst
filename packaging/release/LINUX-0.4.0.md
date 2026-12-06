# Quant Futures Workstation 0.4.0 for Linux x86-64

Stable standalone CPU application. Tested on Ubuntu 22.04 with X11. The archive includes Qt, the two qualified Anaconda-based runtimes, all 15 official models and the recorded ETH demonstration. The Python development library is a separate product.

```sh
sha256sum --check --ignore-missing SHA256SUMS
tar -xzf quant-workstation-0.4.0-linux-x86_64.tar.gz
./quant-workstation-0.4.0/install.sh
```

Launch **Quant Futures Workstation** from the application menu. Select **Recorded ETH · January 2020**, **fixed5k / shared**, then **Start observation**. Replaying 248,000 trades produced 116 completed bars across the five configurations and two fixed5k scores. The installed backend reproduced the same bars, tails and scores after a mid-bar restart. Leave room for the extracted application, the per-user installation (about 2 GiB each) and recordings.

Production Binance connectivity is unqualified. Offline replay needs no exchange account. See the [workstation guide](https://github.com/jemi2k/quant_patchtst/blob/master/docs/WORKSTATION.md), [qualification](https://github.com/jemi2k/quant_patchtst/blob/master/qualification/workstation-v1/README.md) and [installation checklist](https://github.com/jemi2k/quant_patchtst/blob/master/docs/INSTALLATION_TESTS.md). The accompanying license package includes MIT terms for the project source and official weights and separate third-party notices.
