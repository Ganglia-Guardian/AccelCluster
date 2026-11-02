function processData_orig2025(data, Sensor, sessionID)
% This function processed acceleration and gyroscope data
%
% 
% INPUTS:
%       Data - Session sensor data from Jonathan's DataOutput structure
%       SensorVars   - Sensor variables structure with freq and sensor ranges 
%  

%% Saving variables
filename = 'DataOutput';
savePath = './AccProcessedData/';

%% Variables
fs = Sensor.Vars.fs;
ac_rng = Sensor.Vars.accRg;
gyr_rng = Sensor.Vars.gyrRg;

%% Processing
motion_ts = data{sessionID,1}(:,2);

acc = data{sessionID,1}(:,3:5) .*(ac_rng / 32768);
gyr = data{sessionID,1}(:,6:8) .*(gyr_rng / 32768);

% filtering
x = medfilt1(acc(:,1),7);
y = medfilt1(-acc(:,2),7); % Add Negative sign to correct the orientation "-" 05/18/19 by Zirong 
z = medfilt1(acc(:,3),7);

x_gyro = medfilt1(gyr(:,1),7);
y_gyro = medfilt1(gyr(:,2),7);
z_gyro = medfilt1(gyr(:,3),7);

% BA component for the cutoff value calculation
% 1st order butterworth filter normalized to half the sampling frequency
f_cut = 0.5; % cutoff frequency in Hertz
[b,a] = butter (1, f_cut/(fs/2), 'high'); % 1st order highpass butterworth normalized
% the Body acceleration signals
x_BA = filtfilt(b, a, x);
y_BA = filtfilt(b, a, y);
z_BA = filtfilt(b, a, z);
x_GA = x - x_BA;
y_GA = y - y_BA;
z_GA = z - z_BA;
totAccelBA = sqrt((x_BA.^2)+(y_BA.^2)+(z_BA.^2));
totAccel = sqrt((x.^2)+(y.^2)+(z.^2));

% Saving variables
Sensor.motion_ts = motion_ts;

Sensor.accel.x = x;
Sensor.accel.y = y;
Sensor.accel.z = z;
Sensor.accel.x_BA = x_BA;
Sensor.accel.y_BA = y_BA;
Sensor.accel.z_BA = z_BA;
Sensor.accel.x_GA = x_GA;
Sensor.accel.y_GA = y_GA;
Sensor.accel.z_GA = z_GA;
Sensor.accel.totAccel = totAccel;
Sensor.accel.totAccelBA = totAccelBA;

Sensor.gyro.x = x_gyro;
Sensor.gyro.y = y_gyro;
Sensor.gyro.z = z_gyro;

%% Saving
if ~exist(savePath,'dir') % create save results directory...
    mkdir(savePath);
end
save([savePath filename '_' num2str(sessionID) '_processed.mat'], 'Sensor');


end

