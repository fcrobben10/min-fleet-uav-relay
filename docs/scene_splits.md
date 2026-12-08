# Scene splits

| Split | Scene indices | Notes |
| --- | --- | --- |
| train | 0-239, 500-999, 4000-5999 | 2740 synthetic training scenes |
| validation | 240-269 | 30 synthetic scenes (model selection) |
| development | 270-299 | 30 synthetic scenes (planner settings only) |
| test | 300-499 | 200 held-out synthetic scenes |
| hard pool | 1000-1999 | 1000 synthetic scenes; missions that need three UAVs form the hard group |
| gentler synthetic | 2000-2059 | 60 scenes, relief 50-100 m |
| more rugged synthetic | 2100-2159 | 60 scenes, relief 180-250 m |
| real DEM, training-like relief | 3000- | 40 FABDEM scenes, relief 100-180 m |
| real DEM, more rugged | 3100- | 30 FABDEM scenes, relief 180-250 m |

Real-terrain scenes actually used: 70 (see `real_dem_tiles.csv`).

