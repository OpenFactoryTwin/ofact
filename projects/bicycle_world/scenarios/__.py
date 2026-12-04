import spade

class Probe(spade.agent.Agent):
    pass

async def main():
    a = Probe("probe@localhost", "probe")
    await a.start(auto_register=True)
    print("LOGIN OK", a.is_alive())
    await a.stop()

spade.run(main())
