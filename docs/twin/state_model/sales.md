<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- This file was developed with AI assistance. -->

# Sales

In the ***sales*** area, the order object represents the core element. 
An order object is associated with a product configured by the customer.

Figure 1 shows how the sales area connects to the shop floor.

<div align="center">
  <img src="../../../assets/imgs/sales%20unit.png" width="600" height="400" />
  <p class="ofact-caption">Figure 1: Connection from the sales area to the shop floor.</p>
</div>

The order contains a pool of features that are chosen by a customer. 
Eventually, the feature pool specifies a product configuration that can be highly individual. 
E.g., a bicycle that consists of a sport frame, a disc brake and other features. 
If, for example, the disc brake is broken down further in a bill of materials, the feature can consist of several parts, 
which are processed in one or more processes. The logic is taken from complex product configuration systems 
as used in the automotive industry. The idea is that the feature pool of the (sales-) order is used as input 
for the work order that define the processes need to be executed.

## How is the bill of material modelled?

In general, the state model has either a class for Bill of Material (BOM) nor any attribute contains the BOM explicitly.
Nevertheless, the BOM is derivable from the execution of all value_added_processes of an order 
by considering the transformation.
Additionally, since parts have a kind of BOM inside them, the final product holds the BOM, if completed.
In addition, a virtual simulation of the value added processes provides the possibility to derive the BOM.
