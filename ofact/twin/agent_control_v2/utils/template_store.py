"""
Templates are used to assign incoming messages to the right behaviour.
The TemplateStore defines a basic set of such templates and
 offers functionality to build custom templates based on metadata-dictionaries and combine multiple ones.
"""

# Imports Part 1: Standard Imports
from enum import Enum
from typing import List
from functools import reduce


# Imports Part 2: PIP Imports
from spade.template import Template

# Imports Part 3: Project Imports
from ofact.helpers import setup_dual_logger

# setup
logging = setup_dual_logger()  # get (or setup) logger


class FIPAProtocol(Enum):
    CNET = "CNET"


class TemplateStore:
    """
    Defines a basic set of such templates and offers functionality to build custom templates based on
     metadata-dictionaries.
    The FIPA-Protocol is extended by the (widely spread) performative inform-result.
    The agent control v2 uses two types of Agents - this ist represented by having two ontologies:
     Executing Agents Listen for EXECUTE and ask for PLAN; Order-Agents the other way around.
    """

    def __init__(self):
        """
        initializes the basic templates for the template store
        """

        self.CFP_PLAN = self.create_OWLS_template(
            {
                "performative": "cfp",
                "ontology": "PLAN",
                "protocol": FIPAProtocol.CNET.value,
            }
        )
        self.PROPOSE_PLAN = self.create_OWLS_template(
            {
                "performative": "propose",
                "ontology": "PLAN",
                "protocol": FIPAProtocol.CNET.value,
            }
        )
        self.ACCEPT_PROPOSAL_PLAN = self.create_OWLS_template(
            {
                "performative": "accept-proposal",
                "ontology": "PLAN",
                "protocol": FIPAProtocol.CNET.value,
            }
        )
        self.CANCEL_PLAN = self.create_OWLS_template(
            {
                "performative": "cancel",
                "ontology": "PLAN",
                "protocol": FIPAProtocol.CNET.value,
            }
        )
        self.REFUSE_PLAN = self.create_OWLS_template(
            {
                "performative": "refuse",
                "ontology": "PLAN",
                "protocol": FIPAProtocol.CNET.value,
            }
        )
        self.REJECT_PROPOSAL_PLAN = self.create_OWLS_template(
            {
                "performative": "reject-proposal",
                "ontology": "PLAN",
                "protocol": FIPAProtocol.CNET.value,
            }
        )
        self.INFORM_RESULT_PLAN = self.create_OWLS_template(
            {
                "performative": "inform",
                "ontology": "EXECUTE",
                "protocol": FIPAProtocol.CNET.value,
            }
        )

    @staticmethod
    def create_OWLS_template(metadata_dict: dict):
        """
        Used to create a spade-template of the OWL-S Language based on a metadata-dict.
            Templates are used to assign incoming messages to the right behaviour.
            Only messages which suit to an appropriate template are assigned.

        "language": "OWL-S" refers to the Web Ontology Language for Services. It is a semantic markup language based
            used to formally describe web services — what they do, how they work, and how to invoke them.
            Basically it tells other agents that the message includes metadata like ontology, performative etc.

        :param metadata_dict: dictionary specifying the metadata of the Template
        :return: Spade template object including metadata for the OWL-S Language
        """
        logging.debug(f"new template created: {metadata_dict}")

        tpl = Template()
        tpl.metadata = {md_key: md_value for md_key, md_value in metadata_dict.items()}
        tpl.set_metadata("language", "OWL-S")

        return tpl

    @staticmethod
    def get_combined_template(template_lst: List[Template]) -> Template:
        """
        Combine multiple SPADE templates into an XORTemplate using Spade-(^) operations.
        :param template_lst: list of Templates to combine
        :return: XORTemplate, combining all unique entries of the list (used for advanced message-filtering).
        """
        if not template_lst:
            return Template()
        if len(template_lst) > 5:
            logging.warning(
                f"template list was longer than expected ({len(template_lst)} items)"
            )
        return reduce(lambda x, y: x ^ y, template_lst)
