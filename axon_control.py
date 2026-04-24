import bittensor as bt

wallet = bt.wallet(name="score", hotkey="hot5")
subtensor = bt.subtensor(network="finney")  # or your network

axon = bt.axon(
    wallet=wallet,
    port=8000,
    ip="89.169.108.20",
    external_port=8000,
    external_ip="89.169.108.20"
)

axon.serve(netuid=44, subtensor=subtensor)