# VGGT-Omega + ManiFlow for Cable Disentanglement

## Task

Dual-UR10e cable disentanglement using a fixed ZED RGB-D camera.

The left arm holds an entangled pair of cable. The right arm must approach,
identify and clamp the other cable, then move away to disentangle.

## Vanilla ManiFlow baseline

Observation:
- 1024 XYZRGB point-cloud samples per frame in Zarr
- 2 observation steps
- 14-D robot state

Point-cloud policy:
- FPS downsamples point cloud to 128 points
- RGB disabled in the vanilla RoboTwin ManiFlow configuration

Observed behaviour:
- macro approach movement learned
- gripper closes at approximately the correct task phase
- pull-away movement learned
- precise cable clamping remains unreliable

## Proposed perception pipeline

ZED RGB-D
-> depth filtering to ignore backgrounds
-> 4096 XYZRGB points
-> FPS 512 points
-> ManiFlow point encoder

VGGT-Omega RGB sequence inference will later provide geometry-aware and
temporal visual features for additional ManiFlow conditioning.

## Research hypothesis

The vanilla 128-point representation is too sparse for reliable localization
of thin, occluded cables. Preserving denser local geometry and adding
VGGT-Omega spatiotemporal features may improve cable-level grasp localization.
This integration borrows the fast-slow architecture from R3DP.
