# Zero-shot CRAFT Hand Control

A few shortcomings identified from zero-shot rollout on the hand with CRAFT fingers-
1. CRAFT fingers are thinner. Keeping them apart creates less contact surface. They should be close as CRAFT hand design. -> Move fingers closer.
2. When grasping an object, predicted control of thumb makes it facing away from fingers (not opposition). So, grasping fails. -> Make predictions create opposition in craft.
  -- test creating opposition with same joint control for both allegro and craft hand 
3. The CRAFT medial and distal joints are curled more than needed. There should be less curl in them. -> Decrease kp in coupled medial-distal.   