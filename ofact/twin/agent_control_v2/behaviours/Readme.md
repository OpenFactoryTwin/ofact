# behaviours

The `behaviours` folder contains the Spade behavior classes that define the actions and decision-making processes of the
agents in the system. Behavior classes are essential to the agent-based system and define the core functionality of how 
agents perform tasks, make decisions, and evolve based on their environment and interactions. 
One agent runs usually multiple behaviors at the same time while multiple agents could use the same kind behaviour.


## Structure
Each behavior in this folder typically corresponds to a specific aspect of an agent’s functionality or decision-making process.
Spade provides multiple kinds of base-behaviours. 

Within `agent control v2` most complex behaviours use an **FSM-behaviour**.

### Overview of Behaviours
- **name:** description #TODO
- **name:** description #TODO
- **name:** description #TODO
- **name:** description #TODO
- **name:** description #TODO

## Usage
To use or extend the behaviors in your agents, simply import and apply them in your agent definitions. For example:

```python
from ofact.twin.agent_control_v2.agents.basic import DigitalTwinAgent
from ofact.twin.agent_control_v2.behaviours import < behavior_class >


class MyAgent(DigitalTwinAgent):
    def setup(self):
        self.behavior = < behavior_class > (self)
        self.add_behavior(self.behavior)
```

## Contributing
If you develop a new behavior or improve an existing one, feel free to contribute by submitting a pull request. Be sure to document the behavior clearly, including its purpose and any dependencies it might have.