<!-- This file was developed with AI assistance. -->
# Bicycle Factory

`projects/bicycle_world` is a bicycle assembly reference model, designed and validated
with an expert from the automotive sector. It shows integrated scheduling in a matrix
production: the part flow is scheduled together with the main products. Figure 1 shows its layout and priority graph.

![Bicycle factory layout and priority graph](imgs/bicycle_factory_layout.png)

<p class="ofact-caption">Figure 1: Layout and priority graph of the bicycle factory.</p>

- **Work stations:** five, each processing one bicycle at a time. Most are
  standardized and can execute several assembly processes; the painting station only
  paints and is the bottleneck (about five times the mean assembly time).
- **Part supply:** a supermarket always holds enough parts. Part AGVs bring high variant
  parts to the part buffers of the work stations; main part AGVs carry the bicycle frame.
  Every AGV carries one part at the same speed.
- **Products:** an Order chooses one feature from each of 11 feature clusters — one of
  nine frames plus some of 141 parts in 17 to 22 value added processes, about 600 million
  product configurations. Some processes are optional (e.g. mudguard).
- **Times:** part supply about 60 s, value added processes 98 s on average;
  all process times are deterministic.

## Files

The current models are in `scenarios/current/models/` (`state/`, `agents/`,
`generation/`, `scenarios/`); `main_v2.py` there runs the bicycle factory with the agent
control version 2.
