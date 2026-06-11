# Zero-shot CRAFT Hand Control

Zero-shot inference observations and improvements 

**Observation 1** 

CRAFT fingers are thinner. Keeping them apart creates less contact surface. They should be close as CRAFT hand design.

Improvement : Move fingers closer.

Implemented? Yes.

**Observation 2**

When grasping an object, predicted control of thumb makes it facing away from fingers (not opposition). So, grasping fails. 

Observation
- The current CRAFT thumb mapping keeps `thumb_2` and `thumb_3` on their full
  physical XML control ranges, while `thumb_mcp` starts from Allegro `thj0`'s
  lower value instead of CRAFT's fully tucked physical lower stop.
- CRAFT's initial thumb orientation is different from Allegro. From initial
  pose, Allegro's medial 100% moves it to other fingers, but CRAFT's medial
  100% moves it towards palm.

Improvement: 
- Make predictions create opposition in craft.
- Test creating opposition with same joint control for both allegro and craft hand 

Implemented? No. 

**Observation 3** 

The CRAFT medial and distal joints are curled more than needed. There should be less curl in them. 

Improvement: 
- Decrease kp in coupled medial-distal.

Implemented? Yes. 

**Observation 4** 

Even after reducing kp, CRAFT medial and distal joints are curled more than needed. There should be less curl. 

Observation: 
1. Allegro trained model predicts high distal values. Averaging with distal makes finger curl. 
2. Allegro finger can move backward and does not make 90% at 100% control value I think. When grasping, it's at 70% So, CRAFT's control limit should be truncated. 

Improvement: 
1. Instead of averaging medial and distal of allegro for craft's coupled joint control, ignore allegro's distal and only consider allegro's medial. 
2. Reduce non-thumb CRAFT control limit for coupled distal + medial to 75%. We have done similar scaling for sideways (where we scaled the range to 10%)

Implemented? Yes.
