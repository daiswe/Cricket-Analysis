import bittensor as bt
import asyncio

wallet = bt.wallet(name="score", hotkey="hot5")
subtensor = bt.AsyncSubtensor(network="finney")  # or your network

netuid = 44

metagraph = asyncio.run(subtensor.metagraph(netuid))
print(metagraph.hotkeys)
print(metagraph.axons)

for uid, hotkey in enumerate(metagraph.hotkeys):
    axon = metagraph.axons[uid]
    if not axon.ip or not axon.port:
        continue

    print(f"UID: {uid}, Hotkey: {hotkey}, IP: {axon.ip}, Port: {axon.port}")