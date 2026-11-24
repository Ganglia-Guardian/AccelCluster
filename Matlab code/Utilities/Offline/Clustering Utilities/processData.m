function processData(data, Sensor, sessionID)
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
x = myMedFilt1(acc(:,1),7);
y = myMedFilt1(-acc(:,2),7); % Add Negative sign to correct the orientation "-" 05/18/19 by Zirong 
z = myMedFilt1(acc(:,3),7);

x_gyro = myMedFilt1(gyr(:,1),7);
y_gyro = myMedFilt1(gyr(:,2),7);
z_gyro = myMedFilt1(gyr(:,3),7);

% BA component for the cutoff value calculation
% 1st order butterworth filter normalized to half the sampling frequency
f_cut = 0.5; % cutoff frequency in Hertz
%[b,a] = butter_highpass_manual (1, f_cut/(fs/2), 'high'); % 1st order highpass butterworth normalized
% the Body acceleration signals
x_BA = butter_highpass_manual(x, f_cut, fs);
y_BA = butter_highpass_manual(y, f_cut, fs);
z_BA = butter_highpass_manual(z, f_cut, fs);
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

function y = myMedFilt1(x, w)
    % Simple 1-D median filter (replicates 'medfilt1' behavior for odd window sizes)
    n = length(x);
    y = zeros(size(x));
    half = floor(w/2);
    for i = 1:n
        left = max(1, i - half);
        right = min(n, i + half);
        y(i) = median(x(left:right));
    end
end

function y = butter_highpass_manual(x, fc, fs)
    % 1st-order Butterworth high-pass filter (manual implementation)
    % x: signal
    % fc: cutoff frequency (Hz)
    % fs: sampling frequency (Hz)

    % Pre-warp for bilinear transform
    K = tan(pi * fc / fs);
    norm_factor = 1 / (1 + K);

    % High-pass coefficients
    b0 = 1 * norm_factor;
    b1 = -1 * norm_factor;
    a1 = -(1 - K) * norm_factor; % = a(2) of [b,a] = butter(1, fc/(fs/2), 'high'); pole at +(1-K)/(1+K)

    y = zeros(size(x));
    % Apply difference equation (like a direct form I)
    for n = 2:length(x)
        y(n) = b0*x(n) + b1*x(n-1) - a1*y(n-1);
    end
end

