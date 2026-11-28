@echo off
echo Bang dieu khien thu: http://10.3.72.103:8091/
ssh.exe -t jetson@10.3.72.103 "bash ~/jetson_trials/lane-8091/trial_8091/run.sh"
if errorlevel 1 pause
