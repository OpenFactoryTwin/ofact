import matplotlib.pyplot as plt

amount_agvs = {
    5: {
        "Liefertreue": 34.5,
        "Verspätung": 38.9,
        "Wartezeit frame and handlebar": 0.5,
        "Wartezeit gear shift and brakes": 2.1,
        "Wartezeit lighting and pedal and saddle": 0.7,
        "Wartezeit wheel": 0.2,
        "Wartezeit painting": 0.2,
        "Auslastung frame and handlebar": 51.4,
        "Auslastung gear shift and brakes": 51.2,
        "Auslastung lighting and pedal and saddle": 51.6,
        "Auslastung wheel": 60.5,
        "Auslastung painting": 58.8,
        "Wartezeit AGVs": 0.5,
        "Auslastung AGVs": 69.1,
        "Belegung AGVs": 96.6,
    },
    6: {
        "Liefertreue": 41.1,
        "Verspätung": 20.8,
        "Wartezeit frame and handlebar": 0.8,
        "Wartezeit gear shift and brakes": 2.7,
        "Wartezeit lighting and pedal and saddle": 0.8,
        "Wartezeit wheel": 0.5,
        "Wartezeit painting": 0.8,
        "Auslastung frame and handlebar": 56.8,
        "Auslastung gear shift and brakes": 56.8,
        "Auslastung lighting and pedal and saddle": 56.7,
        "Auslastung wheel": 69.0,
        "Auslastung painting": 62.0,
        "Wartezeit AGVs": 0.6,
        "Auslastung AGVs": 63.2,
        "Belegung AGVs": 97.0,
    },
    7: {
        "Liefertreue": 62.1,
        "Verspätung": 8.3,
        "Wartezeit frame and handlebar": 0.9,
        "Wartezeit gear shift and brakes": 3.3,
        "Wartezeit lighting and pedal and saddle": 1.1,
        "Wartezeit wheel": 0.6,
        "Wartezeit painting": 1.3,
        "Auslastung frame and handlebar": 60.6,
        "Auslastung gear shift and brakes": 61.9,
        "Auslastung lighting and pedal and saddle": 61.1,
        "Auslastung wheel": 72.8,
        "Auslastung painting": 70.8,
        "Wartezeit AGVs": 0.8,
        "Auslastung AGVs": 58.8,
        "Belegung AGVs": 97.3,
    },
    8: {
        "Liefertreue": 69.0,
        "Verspätung": 6.7,
        "Wartezeit frame and handlebar": 1.0,
        "Wartezeit gear shift and brakes": 4.2,
        "Wartezeit lighting and pedal and saddle": 0.9,
        "Wartezeit wheel": 1.1,
        "Wartezeit painting": 1.5,
        "Auslastung frame and handlebar": 60.7,
        "Auslastung gear shift and brakes": 63.0,
        "Auslastung lighting and pedal and saddle": 61.5,
        "Auslastung wheel": 73.5,
        "Auslastung painting": 73.3,
        "Wartezeit AGVs": 1.0,
        "Auslastung AGVs": 52.1,
        "Belegung AGVs": 95.9,
    },
    9: {
        "Liefertreue": 82.8,
        "Verspätung": 5.6,
        "Wartezeit frame and handlebar": 1.0,
        "Wartezeit gear shift and brakes": 4.5,
        "Wartezeit lighting and pedal and saddle": 1.4,
        "Wartezeit wheel": 1.1,
        "Wartezeit painting": 3.6,
        "Auslastung frame and handlebar": 61.6,
        "Auslastung gear shift and brakes": 66.8,
        "Auslastung lighting and pedal and saddle": 63.3,
        "Auslastung wheel": 80.0,
        "Auslastung painting": 76.0,
        "Wartezeit AGVs": 1.2,
        "Auslastung AGVs": 48.4,
        "Belegung AGVs": 94.6,
    },
    10: {
        "Liefertreue": 82.8,
        "Verspätung": 5.4,
        "Wartezeit frame and handlebar": 1.2,
        "Wartezeit gear shift and brakes": 4.6,
        "Wartezeit lighting and pedal and saddle": 1.6,
        "Wartezeit wheel": 1.5,
        "Wartezeit painting": 5.6,
        "Auslastung frame and handlebar": 61.5,
        "Auslastung gear shift and brakes": 66.9,
        "Auslastung lighting and pedal and saddle": 64.5,
        "Auslastung wheel": 83.4,
        "Auslastung painting": 76.0,
        "Wartezeit AGVs": 1.4,
        "Auslastung AGVs": 44.3,
        "Belegung AGVs": 93.8,
    },
    11: {
        "Liefertreue": 82.8,
        "Verspätung": 6.0,
        "Wartezeit frame and handlebar": 1.4,
        "Wartezeit gear shift and brakes": 5.1,
        "Wartezeit lighting and pedal and saddle": 1.6,
        "Wartezeit wheel": 1.7,
        "Wartezeit painting": 5.6,
        "Auslastung frame and handlebar": 61.3,
        "Auslastung gear shift and brakes": 67.0,
        "Auslastung lighting and pedal and saddle": 64.5,
        "Auslastung wheel": 85.0,
        "Auslastung painting": 75.9,
        "Wartezeit AGVs": 1.6,
        "Auslastung AGVs": 40.4,
        "Belegung AGVs": 91.7,
    },
}

plt.plot(
    list(amount_agvs.keys()),
    [amount_agvs[amount]["Liefertreue"] for amount in list(amount_agvs.keys())],
    "r",
    label="Liefertreue Auftrag",
)
plt.plot(
    list(amount_agvs.keys()),
    [
        (
            amount_agvs[amount]["Wartezeit frame and handlebar"]
            + amount_agvs[amount]["Wartezeit gear shift and brakes"]
            + amount_agvs[amount]["Wartezeit lighting and pedal and saddle"]
            + amount_agvs[amount]["Wartezeit wheel"]
            + amount_agvs[amount]["Wartezeit painting"]
        )
        / 5
        for amount in list(amount_agvs.keys())
    ],
    "g",
    label="Wartezeit vor Ressourcen",
)
plt.plot(
    list(amount_agvs.keys()),
    [
        (
            amount_agvs[amount]["Auslastung frame and handlebar"]
            + amount_agvs[amount]["Auslastung gear shift and brakes"]
            + amount_agvs[amount]["Auslastung lighting and pedal and saddle"]
            + amount_agvs[amount]["Auslastung wheel"]
            + amount_agvs[amount]["Auslastung painting"]
        )
        / 5
        for amount in list(amount_agvs.keys())
    ],
    "b",
    label="Auslastung der Ressourcen",
)
plt.legend(loc="best")
plt.xlabel("Anzahl AGVs")
plt.show()

plt.plot(
    list(amount_agvs.keys()),
    [
        amount_agvs[amount]["Auslastung frame and handlebar"]
        for amount in list(amount_agvs.keys())
    ],
    "b",
    label="Auslastung frame and handlebar",
)
plt.plot(
    list(amount_agvs.keys()),
    [
        amount_agvs[amount]["Auslastung gear shift and brakes"]
        for amount in list(amount_agvs.keys())
    ],
    "c",
    label="Auslastung gear shift and brakes",
)
plt.plot(
    list(amount_agvs.keys()),
    [
        amount_agvs[amount]["Auslastung lighting and pedal and saddle"]
        for amount in list(amount_agvs.keys())
    ],
    "g",
    label="Auslastung lighting and pedal and saddle",
)
plt.plot(
    list(amount_agvs.keys()),
    [amount_agvs[amount]["Auslastung wheel"] for amount in list(amount_agvs.keys())],
    "m",
    label="Auslastung wheel",
)
plt.plot(
    list(amount_agvs.keys()),
    [amount_agvs[amount]["Auslastung painting"] for amount in list(amount_agvs.keys())],
    "r",
    label="Auslastung der painting",
)
plt.legend(loc="best")
plt.xlabel("Anzahl AGVs")
plt.show()

plt.plot(
    list(amount_agvs.keys()),
    [
        amount_agvs[amount]["Wartezeit frame and handlebar"]
        for amount in list(amount_agvs.keys())
    ],
    "b",
    label="Wartezeit frame and handlebar",
)
plt.plot(
    list(amount_agvs.keys()),
    [
        amount_agvs[amount]["Wartezeit gear shift and brakes"]
        for amount in list(amount_agvs.keys())
    ],
    "c",
    label="Wartezeit gear shift and brakes",
)
plt.plot(
    list(amount_agvs.keys()),
    [
        amount_agvs[amount]["Wartezeit lighting and pedal and saddle"]
        for amount in list(amount_agvs.keys())
    ],
    "g",
    label="Wartezeit lighting and pedal and saddle",
)
plt.plot(
    list(amount_agvs.keys()),
    [amount_agvs[amount]["Wartezeit wheel"] for amount in list(amount_agvs.keys())],
    "m",
    label="Wartezeit wheel",
)
plt.plot(
    list(amount_agvs.keys()),
    [amount_agvs[amount]["Wartezeit painting"] for amount in list(amount_agvs.keys())],
    "r",
    label="Wartezeit der painting",
)
plt.legend(loc="best")
plt.xlabel("Anzahl AGVs")
plt.show()

plt.plot(
    list(amount_agvs.keys()),
    [amount_agvs[amount]["Wartezeit AGVs"] for amount in list(amount_agvs.keys())],
    "r",
    label="Auslastung AGVs",
)
plt.legend(loc="best")
plt.xlabel("Anzahl AGVs")
plt.show()
