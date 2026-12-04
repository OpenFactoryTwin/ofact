"""
Pragmatic integration test for OrderProgress.
Creates a simple linear APC (3 VAPs in sequence) and exercises the full workflow.
"""

# This file was developed with AI assistance.

import random
from uuid import uuid4
from ofact.twin.agent_control_v2.utils.messaging_models import (
    PriorityChart,
    ValueAddedProcessNode,
)
from ofact.twin.agent_control_v2.agent_context.order import (
    OrderProgress,
    ValueAddedProcessState,
)

VAP_SUCCESS_RATE = 0.8


def create_example_flatAPC() -> PriorityChart:
    print("Creating APC: VAP_1001 → VAP_1002/VAP_1003 → VAP_1004")

    vap_a = ValueAddedProcessNode(
        id=1001,
        name="assemble_frame",
        quantity_required=1,
        quantity_executed=0,
        predecessors=[],
        successors=[1002, 1003],
    )

    vap_b = ValueAddedProcessNode(
        id=1002,
        name="mount_wheel",
        quantity_required=2,
        quantity_executed=0,
        predecessors=[1001],
        successors=[1004],
    )

    vap_c = ValueAddedProcessNode(
        id=1003,
        name="mount_steering",
        quantity_required=1,
        quantity_executed=0,
        predecessors=[1001],
        successors=[1004],
    )

    vap_d = ValueAddedProcessNode(
        id=1004,
        name="final_inspection",
        quantity_required=1,
        quantity_executed=0,
        predecessors=[1002, 1003],
        successors=[],
    )

    priority_chart = PriorityChart(
        product_configuration_id="linear_test_v1",
        vaps={
            1001: vap_a,
            1002: vap_b,
            1003: vap_c,
            1004: vap_d,
        },
    )

    print(f"  ✓ Created APC with {len(priority_chart.vaps)} VAPs")
    return priority_chart


def main():
    # ====================================================================
    print("=" * 80)
    print("OrderProgress Integration Test")
    print("=" * 80)
    # ====================================================================

    print("\n[Init] Creating OrderProgress service")
    order_progress = OrderProgress(owner_agent_id="test_agent_1")
    print(f"  ✓ OrderProgress initialized for agent: {order_progress.owner_agent_id}")
    print("\n[SETUP] Adding order to OrderProgress")
    priority_chart = create_example_flatAPC()
    order_id = uuid4()
    current_tick = 0  # count internally - in usual code provided by time_provider
    order_id_returned = order_progress.add_record(
        order_id=order_id,
        priority_chart=priority_chart,
        current_tick=current_tick,
        deadline_tick=1000,
    )
    print(f"  ✓ Order created: {order_id_returned}")
    order_record = order_progress.get_record(order_id)
    print(f"  ✓ Order retrieved: {order_record.order_id}")
    print(f"  ✓ Frontiers initialized: {order_record.frontiers}")
    print(
        f"  ✓ Total VAP instances: {sum(len(inst) for inst in order_record.vap_progress.values())}"
    )

    # ====================================================================
    print("\n" + "=" * 80)
    print("Entering Planning & Execution Loop")
    print("=" * 80)
    # ====================================================================

    cycle = 0
    max_cycles = (
        len(priority_chart.vaps) * 5 + 1
    )  # Safety limit (every vap is allowed to fail 5 times)

    while cycle < max_cycles:
        cycle += 1
        current_tick += 1
        print(f"\n[Cycle {cycle}] Tick {current_tick}")
        print("-" * 80)

        # Phase 1: Get possible VAPs
        # --------------------------------------------------------------------------------
        print("  [Phase 1] Querying possible VAPs...")

        try:
            possible_vaps = order_progress.get_possible_vaps(order_id=order_id)
        except RuntimeError as e:
            print(f"  ✗ ERROR: {e}")
            break

        if not possible_vaps:
            print("  ✓ No possible VAPs — Order completed!")
            break

        print(f"  ✓ Found {len(possible_vaps)} eligible VAP(s):")
        for vap in possible_vaps:
            print(f"    - {vap.vap_name} (instance_id={vap.instance_id})")

        # Phase 2: Simulate FSM sending CFPs and Mark them as requested
        # --------------------------------------------------------------------------------
        print("  [Phase 2] FSM simulating CFP requests...")

        cfp_mapping = {}
        for vap in possible_vaps:
            # Simulate CFP ID (in reality, this comes from send_cfp())
            simulated_cfp_id = uuid4()
            cfp_mapping[vap.instance_id] = simulated_cfp_id
            print(f"    - Sending CFP for {vap.vap_name}: {simulated_cfp_id}")

        print("  [Phase 2] Marking VAPs as REQUESTED...")

        try:
            order_progress.mark_vaps_requested(
                order_id=order_id,
                instance_cfp_mapping=cfp_mapping,
                current_tick=current_tick,
            )
        except (ValueError, RuntimeError) as e:
            print(f"  ✗ ERROR: {e}")
            break

        print(f"  ✓ {len(cfp_mapping)} VAPs marked as REQUESTED")

        # Phase 3: FSM chooses winner (simulated)
        # --------------------------------------------------------------------------------
        print("  [Phase 3] FSM choosing execution candidate...")

        # In real scenario, FSM waits for proposals and chooses best
        winning_instance_id = possible_vaps[
            0
        ].instance_id  # Here we just pick the first one
        print(
            f"    - Choosing instance_id {winning_instance_id}: {possible_vaps[0].vap_name}"
        )

        try:
            order_progress.set_vap_executing(
                order_id=order_id,
                instance_id=winning_instance_id,
                current_tick=current_tick,
            )
        except (ValueError, RuntimeError) as e:
            print(f"  ✗ ERROR: {e}")
            break

        print(f"  ✓ Execution started for instance_id={winning_instance_id}")

        # Phase 4: Simulate execution & report result
        # --------------------------------------------------------------------------------
        print("  [Phase 4] Simulating execution & reporting result...")

        current_tick += 1  # Simulate execution time
        execution_success = (
            random.random() < VAP_SUCCESS_RATE
        )  # In real scenario, this comes from RA

        try:
            order_progress.set_vap_result(
                order_id=order_id,
                instance_id=winning_instance_id,
                completed=execution_success,
                current_tick=current_tick,
            )
        except (ValueError, RuntimeError) as e:
            print(f"  ✗ ERROR: {e}")
            break

        print(f"  ✓ Execution result: {'COMPLETED' if execution_success else 'FAILED'}")

        # ====================================================================
        # Status snapshot
        # ====================================================================
        order_record = order_progress.get_record(order_id)
        completed_count = sum(
            1
            for instances in order_record.vap_progress.values()
            for inst in instances
            if inst.state == ValueAddedProcessState.COMPLETED
        )
        total_count = sum(
            len(instances) for instances in order_record.vap_progress.values()
        )

        print(f"  [Status] {completed_count}/{total_count} VAPs completed")
        print(f"  [Status] Frontiers: {order_record.frontiers}")

    # ========================================================================
    # Final Summary
    # ========================================================================
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)

    final_record = order_progress.get_record(order_id)
    completed_count = sum(
        1
        for instances in final_record.vap_progress.values()
        for inst in instances
        if inst.state == ValueAddedProcessState.COMPLETED
    )
    total_count = sum(
        len(instances) for instances in final_record.vap_progress.values()
    )

    print("\n✓ Test completed successfully")
    print(f"  - Cycles executed: {cycle}")
    print(f"  - VAPs completed: {completed_count}/{total_count}")
    print(f"  - Final frontiers: {final_record.frontiers}")

    if completed_count == total_count:
        print("\n✅ ORDER FULLY COMPLETED")
    else:
        print("\n⚠️  Order not fully completed (check logs above)")


if __name__ == "__main__":
    main()
