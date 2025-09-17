function []=MotionProcessingOnlineJT(motionData)

tic;
data=[];
data=motionData;
Sensor.Vars.fs = 200;
Sensor.Vars.accRg = 4;
Sensor.Vars.gyrRg = 1000;
fs = Sensor.Vars.fs;
[Sensor, tABA, tA] = processDataOnlineJT(data, Sensor);
load('./hardHist.mat');
[ StructData, vars ] = findFeaturesOnlineJT(Sensor,hardHist,StructData);toc
end


%% Create DataOutput file from motionData
% data=[];
% data=motionData; %input 

%% Parameters

%% Variables

% tic
% Sensor.Vars.fs = 200;    % accel frequency
% Sensor.Vars.accRg = 4;   % accel range    
% Sensor.Vars.gyrRg = 1000; % gyro range   
% toc

% ----

%% Analysis

    %% Open processed data
%        [Sensor] = processDataOnlineJT(DataRaw, Sensor);
%         data = Sensor; %clear Sensor;
    %% Get data structure with features and thresholds
    
%     tic;method = 'hardcoded';toc
%     tic
%     load('/Users/jonathantang/Documents/MATLAB/Online Project/Online Project Functions/Modified Filipe MATLAB/Vitor Utilities/hardHist.mat'); %loading hardcoded thresholds
%     toc
%     
%     tic
%     load('./hardHist.mat'); %loading hardcoded thresholds
%     toc
%     
%     [ StructData, vars ] = findFeaturesOnlineJT(Sensor,hardHist,StructData);
% 
%     vars.method = method;
%     vars.session = session;
%     
% end

    


