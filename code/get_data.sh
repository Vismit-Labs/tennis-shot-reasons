#!/bin/bash
# The professionals' matches, as they were when the study was made. Jeff Sackmann and contributors, CC BY-NC-SA 4.0.
set -e
mkdir -p data && cd data
git clone https://github.com/JeffSackmann/tennis_MatchChartingProject.git mcp && cd mcp && git checkout 4d704ceefc1348940b5daaab15d8c424ee21d984
