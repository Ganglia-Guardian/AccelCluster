function [Clusters, Sensor]=VPAPPZirong(pairedextractedacced,fileid)
%
%% This file runs the analysis on Jonathan's data
%  

addpath(genpath('C:\Users\gangliagurdian\Desktop\Unsupervised Learning\unsupervised\Matlab code\Utilities\Offline'))
addpath(genpath('C:\Users\gangliagurdian\Desktop\Unsupervised Learning\unsupervised\Matlab code\Utilities\Online'))
addpath(genpath('C:\Users\gangliagurdian\Desktop\Unsupervised Learning\unsupervised\Matlab code\Utilities\Offline\Clustering Utilities'))

% addpath(genpath('./ProcessedData/'));
AccDir = ('./AccProcessedData');
if ~exist(AccDir);
    mkdir(AccDir);
end
addpath(genpath('./AccProcessedData/'));
%% Create DataOutput file from pairedextractedacced
fileid=1;
DataOutput{1,1}=pairedextractedacced(fileid).truncmotiondata(:,2:end);

%% Parameters
filename = 'DataOutput'; %save same folder
save('./DataOutput.mat')

savePath = './AccProcessedData/';
DataRaw = load(filename','DataOutput');
DataRaw = DataRaw.DataOutput;
nr_sessions = size(DataRaw,1);

%% Variables
Sensor.Vars.fs = 200;    % accel frequency %200
Sensor.Vars.accRg = 4;   % accel range    8 is original %4
Sensor.Vars.gyrRg = 1000; % gyro range   250 is original %1000

% ----
fs = Sensor.Vars.fs;

%% Analysis
for session = 1%:nr_sessions
%% Open processed data
    if ~exist(['./AccProcessedData/' filename '_' num2str(session) '_processed.mat'],'file')
        processData(DataRaw, Sensor, session);
    end
    load(['./AccProcessedData/' filename '_' num2str(session) '_processed.mat']);
    data = Sensor; %clear Sensor;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   v %clear Sensor;
    
    %% Get data structure with features and thresholds
    %
    % Method 'threshold' - Otsu based thresholds
    % Method 'generic' - 10 equal binned thresholds
    % Method 'hardcoded' - Predetermined threshold values. If Structdata with
    %         previous calculated threshold is inputed with hardcoded method 
    %         only the existing hardHist values are updated.
    %
    % ex. load('../histCutOff');
    %     hardHist = histCutOff.func;
    %     [ StructData, vars ] = findFeatures(Sensor,'hardcoded',hardHist,StructData);
    %

     
    [ StructData, vars ] = findFeatures(data,'generic');

    method = 'hardcoded';
    load('C:\Users\gangliagurdian\Desktop\Unsupervised Learning\unsupervised\Matlab code\Utilities\Offline\Clustering Utilities\hardHistNew.mat'); %loading hardcoded thresholds
    
    hardHist=hardHistNew;%JT for new hardhist
    clear hardHistNew;
   
    [ StructData, vars ] = findFeatures(data,method,hardHist,StructData);% 05/18/19 by Zirong 
%     [ StructData, vars ] = findFeaturesZirong(data,method,hardHist,StructData);%,
    vars.method = method;
    vars.session = session;
    
    
    %% Find changepoints
    %
    % binSize - window size for the changepoint calculation
    % option  - 1 uses histogram segmentation thresholds,
    %           2 uses a 10 bin histogram between the min and maximum of 
    %             StructHistData.BB variables.
    %           3 uses StructData previous thresholds calculations.
    %         For options 1 and 2 StructHisData must be given for option 3
    %         is not necessary.
    % cutOffPer - cutoff value for peak changepoint (default is 10 correspondig to 1/10 of maximum)
    % cutOff    - cut off value for chagepoints in case we want a specific value
    % 
    %
    % -------
    % ex: [winChangePts, winVectors, minPeak, windowSizeDistribution] =...
    %     findChangepoints( binSize, StructData, [], 1, 10); 
    %
    % ex2:[winChangePts, winVectors, minPeak, windowSizeDistribution] =...
    %     findChangepoints( binSize, StructData, StructData.histCutOff, 2, 10); 
    %

%     binSize = 100;
%     changepointOption = 2;
%     cutOffPer = [];
%     cutOff = 0.12;
%     [ winChangePts, winVectors, minPeak, windowSizeDistribution, changePts ] = ...
%               findChangepoints( binSize, StructData, StructData.histCutOff, changepointOption, 8);
          
          
    %% Building matrix from changepoints blocks or unitBins
    %
    % option     - 1 uses changepoints, 
    %              2 uses constant window size
    % winVectors - winvectors from previous function or single value of window 
    %              size in case of option 1
    % unityBin   - the unit size block within each changepopint block (the round number essentially).
    %                     
    % distortion - In case of option 2 is the matrix with all the constant size
    %              blocks. The winChangePts in constant size bins.
    %
    % ex: [ newWin, distortion ] = runBuildMatrix(StructData, 1, winVectors, 50);
    % ex: [ newWin, winChangePts ] = runBuildMatrix(StructData, 2, winVectors, 50);

    winVectors = 60; %window size
    [ newWin, windowMatrix ] = runBuildMatrix(StructData, 2, winVectors, 20);
    
    %% Clustering

    % Building similarities
    % option: 1 normal hist intersection(default). 
    %         2 EMD (Earth mover's distance).
    % degen: if 100 removes upper triangle

    threshNR = StructData.histCutOff.threshNr;

    mrds = memory
    [userrds,sysrds] = memory
    disp('Available virtual address space: ')
    disp(sysrds.VirtualAddressSpace.Available)
    disp('Available system memory: ')
    disp(sysrds.SystemMemory.Available)
    disp('Available physical memory: ')
    disp(sysrds.PhysicalMemory.Available)% Open a file for writing
    
    fileID = fopen('RAM_report.txt', 'a');
    fprintf(fileID, '\nPre rDS\n');
    fprintf(fileID, 'MaxPossibleArrayBytes: %e bytes\n', mrds.MaxPossibleArrayBytes);
    fprintf(fileID, 'MemAvailableAllArrays: %e bytes\n', mrds.MemAvailableAllArrays);
    fprintf(fileID, 'MemUsedMATLAB: %e bytes\n', mrds.MemUsedMATLAB);
    fprintf(fileID, 'Available virtual address space: %.4e\n', sysrds.VirtualAddressSpace.Available);
    fprintf(fileID, 'Available system memory: %.4e\n', sysrds.SystemMemory.Available);
    fprintf(fileID, 'Available physical memory: %.4e\n', sysrds.PhysicalMemory.Available);
    fclose(fileID);

    [ Dsim, s ] = runDistanceSim(newWin, threshNR, 2,100);

    % Affinity propagation clustering
    param = min(s(:,3)) %min or mean
    tic;[idxAP,~,~,~] = apclusterSparse(s,param);toc;
    fprintf('Number of clusters: %d\n',length(unique(idxAP)));
    
    
    %% Preparing and saving variables
    % Relabeling clusters
    I = 1:size(Dsim,1); % Since we have no outliers.
    [ apClusters ] = runClusterRelabeling( idxAP,size(Dsim,1),I );

    % Transform windows into original datapoints
    lenghtSignal = length(StructData.func{1,1});
    [ dataPointsClusters ] = findDataPoints( 'fixedWindow', apClusters, lenghtSignal, windowMatrix);

    % Creating structures
    Clusters.idx = apClusters;
    Clusters.idxOriginal = idxAP;
    Clusters.param = param;
    Clusters.dataPoints = dataPointsClusters;
    Clusters.sim = Dsim;
    Clusters.threshNR = threshNR;

    Matrix.win = newWin;
    %Matrix.distortion = distortion;
    Matrix.winChangePts = windowMatrix;
    %Matrix.winVectors = winVectors;
    %Matrix.minPeak = minPeak;
    %Matrix.changePts = changePts;
    Matrix.binSize = winVectors;

    [ Library ] = runClusterLibrary( idxAP, newWin , Dsim);
    
    
    %% Saving
    saveDir = 'test1';
    if ~exist(['./Results/' saveDir],'dir') % create save results directory...
        mkdir(['./Results/' saveDir]);
    end
    savefile = ['./Results/' saveDir filesep 'session_' num2str(session) '_out.mat'];
    save(savefile, 'StructData', 'vars','Clusters', 'Matrix', 'Library', '-v7.3');
    
    runPlotsNoChangepoints % run plots on this session
    saveas(hFig,['Results/' saveDir filesep 'session_' num2str(session) '_thresh'],'png');

%     close all
 
    
end



