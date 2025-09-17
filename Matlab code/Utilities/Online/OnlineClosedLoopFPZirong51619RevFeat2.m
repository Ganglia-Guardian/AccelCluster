%% pipeline for online optogenetic stimulation

% load the library of behavioral clusters 

addpath(genpath('C:\Users\costa\Desktop\Closed_loop_FP\Utilities\Offline'))
addpath(genpath('C:\Users\costa\Desktop\Closed_loop_FP\Utilities\Online'))
addpath(genpath('C:\Users\costa\Desktop\Closed_loop_FP\Utilities\Offline\Clustering Utilities'))

% Create Harp Data Frame to trigger Laser on the Multi Pwm device
TxHarpDataFrame = CreateHarpDataFrame(60, 4, 'U8', 'Write');
TriggerLaser = HarpDataFrameToOsc(TxHarpDataFrame);

% Create Harp Data Frame to start acquisition on the Wear device
TxHarpDataFrame = CreateHarpDataFrame(32, 1, 'U8', 'Write');
StartAcquisition = HarpDataFrameToOsc(TxHarpDataFrame);

% Create Harp Data Frame to stop acquisition on the Wear device
TxHarpDataFrame = CreateHarpDataFrame(32, 0, 'U8', 'Write');
StopAcquisition = HarpDataFrameToOsc(TxHarpDataFrame);

% Create Harp Data Frame to read REG_CONF_SAMPLE_FREQ
TxHarpDataFrame = CreateHarpDataFrame(58, 0, 'U8', 'Read');
ReadSampleFrequency = HarpDataFrameToOsc(TxHarpDataFrame);

% Create Harp Data Frame to read CONF_RANGE_ACC
TxHarpDataFrame = CreateHarpDataFrame(59, 0, 'U8', 'Read');
ReadRangeAcc = HarpDataFrameToOsc(TxHarpDataFrame);

% Create Harp Data Frame to read CONF_RANGE_GYR
TxHarpDataFrame = CreateHarpDataFrame(60, 0, 'U8', 'Read');
ReadRangeGyro = HarpDataFrameToOsc(TxHarpDataFrame);

% Define RX nad TX parameters
rxPort = 51000;
txPort = 51001;
rxTimeout = 10000;  % ms
rxMaxPacketLength = 100;
txRemoteHost = '127.0.0.1';


% Open receive OSC datagram socket and create receive buffer
[WearRxSocket, rxPacket] = OpenRxDatagramSocket(rxPort, rxTimeout, rxMaxPacketLength);

% Open OSC datagram socket to send commands to the Multi Pwm device
MultiPwmTxPort = 51001;
MultiPwmTxSocket = OpenTxDatagramSocket;

% Open OSC datagram socket to send commands to the Wear device
WearTxPort = 51002;
WearTxSocket = OpenTxDatagramSocket;

% Open OSC datagram socket to send commands to the Wear device
WearTxPort = 51002;
WearTxSocket = OpenTxDatagramSocket;

% Open OSC datagram socket to send commands to the Arduino
ArduinoTxPort = 51004; % should it be 51004 or 51002? Zirong 
ArduinoTxSocket = OpenTxDatagramSocket;
% ArduinoOutput1 = CreateHarpDataFrame(32, 1, 'U8', 'Write');
% ArduinoOutput2 = CreateHarpDataFrame(32, 2, 'U8', 'Write');
% ArduinoOutput3 = CreateHarpDataFrame(32, 3, 'U8', 'Write');
ArduinoOutput4 = CreateHarpDataFrame(32, 2, 'U8', 'Write');
ArduinoOutput5 = CreateHarpDataFrame(32, 3, 'U8', 'Write');
ArduinoOutput6 = CreateHarpDataFrame(32, 4, 'U8', 'Write');
ArduinoOutput7 = CreateHarpDataFrame(32, 5, 'U8', 'Write');
ArduinoOutput8 = CreateHarpDataFrame(32, 6, 'U8', 'Write');
% TxArduinoOutput1 = HarpDataFrameToOsc(ArduinoOutput1);
% TxArduinoOutput2 = HarpDataFrameToOsc(ArduinoOutput2);
% TxArduinoOutput3 = HarpDataFrameToOsc(ArduinoOutput3);
TxArduinoOutput4 = HarpDataFrameToOsc(ArduinoOutput4);
TxArduinoOutput5 = HarpDataFrameToOsc(ArduinoOutput5);
TxArduinoOutput6 = HarpDataFrameToOsc(ArduinoOutput6);
TxArduinoOutput7 = HarpDataFrameToOsc(ArduinoOutput7);
TxArduinoOutput8 = HarpDataFrameToOsc(ArduinoOutput8);

% Comand to trigger an Arduino digital output
% Can be sent in any place of the Matlab code
% SendTxDatagram(ArduinoTxSocket, txRemoteHost, ArduinoTxPort, ArduinoOutput3); %//Trigger output 3
SendTxDatagram(ArduinoTxSocket, txRemoteHost, ArduinoTxPort, ArduinoOutput4); %//Trigger output 4  
SendTxDatagram(ArduinoTxSocket, txRemoteHost, ArduinoTxPort, ArduinoOutput5); %//Trigger output 5
SendTxDatagram(ArduinoTxSocket, txRemoteHost, ArduinoTxPort, ArduinoOutput6); %//Trigger output 6  
SendTxDatagram(ArduinoTxSocket, txRemoteHost, ArduinoTxPort, ArduinoOutput7); %//Trigger output 7
SendTxDatagram(ArduinoTxSocket, txRemoteHost, ArduinoTxPort, ArduinoOutput8); %//Trigger output 8  

% SendTxDatagram(ArduinoTxSocket, txRemoteHost, ArduinoTxPort, ArduinoOutput3); //Trigger output 3
% SendTxDatagram(ArduinoTxSocket, txRemoteHost, ArduinoTxPort, ArduinoOutput4); //Trigger output 4  
% SendTxDatagram(ArduinoTxSocket, txRemoteHost, ArduinoTxPort, ArduinoOutput5); //Trigger output 5
% SendTxDatagram(ArduinoTxSocket, txRemoteHost, ArduinoTxPort, ArduinoOutput6); //Trigger output 6  
% SendTxDatagram(ArduinoTxSocket, txRemoteHost, ArduinoTxPort, ArduinoOutput7); //Trigger output 7
% SendTxDatagram(ArduinoTxSocket, txRemoteHost, ArduinoTxPort, ArduinoOutput8); //Trigger output 8  

%% Set OnlineProcessMotionDataJT variables
% Prompt experiment name
    expt = [];
    prompt = 'Please enter expt name as a string: ';
    expt = input(prompt)

    % Prompt cluster
    targetcluster=[];
    prompt = 'Please enter cluster number to display: ';
    targetcluster = input(prompt)
    
    if exist('Library') == 0
        prompt = 'Please load desired Library of animal to workspace, press 1 to continue: ';
        librarycriteria = input(prompt)
    end
        
    
% filter param already calculated
    ProcessInput.a = [1.000000000000000  -0.984414127416097];
    ProcessInput.b = [0.992207063708048  -0.992207063708048];
    fs = 200;
    %f_cut = 0.5;
    % [b,a] = butter (1, f_cut/(fs/2), 'high'):
    
% -- labels = {'z GA', 'x', 'gyr x', 'log(TotAccelBA)'};
    % Histogram cutoffs for the features
    ProcessInput.histCutOffthresh =  {[-inf linspace(-1,1,10) inf],[-inf linspace(-1.5,1,10) inf],[-Inf,-100,-50,0,50,100,Inf],[-Inf,-3,Inf]};%-3 prev
% 

% cluster processing

for i=1:length(targetcluster(1,:))
    tempfile=[];
    tempfile=cell2mat(Library.clusters(1,targetcluster(1,i)));
    ProcessInput.thresh30top(1,i)=prctile(tempfile(:,30),100);
    ProcessInput.thresh30bot(1,i)=prctile(tempfile(:,30),0);
end


% Time variables

    numcycles=[];
    prompt = 'Please enter number of cycles to run experiment on: ';
    numcycles = input(prompt)
    
    fs=200;
    
    framewinsize=60;%winsize in frame numbers    
    
    baselinetime1=0; %minutes to record - off time
    
    numbaselinecycles1=baselinetime1*60/(framewinsize/fs);

    stimulationtime1=20;%stimulation minutes to record - used to calculate the on time
    
    numstimulationcycles1=stimulationtime1*60/(framewinsize/fs);

    % variables

    ProcessInput.accRg = 4;
    ProcessInput.gyrRg = 1000;
    w=1;
    outHist=[];
    
    outHistset=[];
    outHistset=zeros(numstimulationcycles1*numcycles*4,32);
    oHcount=1;
    
    runset=[];
    runset=zeros(numstimulationcycles1*numcycles*4*framewinsize,10);
    rscount=1;
    
    timeset=[];
    timeset=zeros(numstimulationcycles1*numcycles*4*framewinsize,1);
    tscount=1;

    elapsed=[];
    elapsed=zeros(numstimulationcycles1*numcycles*4/2,1);
    epcount=1;
    
    state=[];

%% Send OSC message to start acquisition
    SendTxDatagram(WearTxSocket, txRemoteHost, WearTxPort, StartAcquisition);

%% Looping through cycles of baseline-stimulation rounds

for k=1:numcycles
    %% Control baseline recording 1
    
    state=0; %indicate baseline condition
    
    for i = 0:(numbaselinecycles1-1)
        
        framesReceived = 0;
        
        % Create/clear array of data
        motionData = [];
        timeData=[];
        
        while framesReceived < 60
            % Wait for packet
            [OscRxMessage, sourceHost] = ReceiveRxDatagram(WearRxSocket, rxPacket);
            
            % Retreive Harp Data Frame from OSC message
            rxHarpDataFrame = OscToHarpDataFrame(OscRxMessage);
            
            % Check if it's the expected frame
            if FilterHarpDataFrame(rxHarpDataFrame, 34, 'Event') == 1
                % Save data to buffer
                [frameData frameTimestamp] = ParseHarpDataFrame(rxHarpDataFrame);
                motionData = [motionData; frameData];
                timeData = [timeData; frameTimestamp];
                %              motionData = [motionData;ParseHarpDataFrame(rxHarpDataFrame)];
                if framesReceived == 0
                    tic
                end
                framesReceived = framesReceived + 1;
            end
        end
        
        framesReceived
        
        
        % ======= Process data here =======
        
        
        trigger=0;
        motionData = double(motionData);
        runset(rscount:(rscount+framewinsize-1),:)=motionData;
        timeset(tscount:(tscount+framewinsize-1),1)=timeData;
        
        [trigger, outHistset state]=OnlineProcessMotionDataEmdGroupZirong51619RevFeat2(motionData,ProcessInput, Library, targetcluster, outHistset,state,oHcount);       % UPDATED REVERSED FEATURE 2 SIGN  
        
        oHcount=oHcount+1;
        
        elapsed(epcount,1)=toc;
        
        rscount=rscount+framewinsize;
        tscount=tscount+framewinsize;
        epcount=epcount+1;
    end
    
    m=i;
    
    %% Manipulation VTA stimulation
    
    state=1;
    for i = 0:(numstimulationcycles1-1)
        framesReceived = 0;
        
        % Create/clear array of data
        motionData = [];
        timeData=[];
        
        while framesReceived < 60
            % Wait for packet
            [OscRxMessage, sourceHost] = ReceiveRxDatagram(WearRxSocket, rxPacket);
            
            % Retreive Harp Data Frame from OSC message
            rxHarpDataFrame = OscToHarpDataFrame(OscRxMessage);
            
            % Check if it's the expected frame
            if FilterHarpDataFrame(rxHarpDataFrame, 34, 'Event') == 1
                % Save data to buffer
                [frameData frameTimestamp] = ParseHarpDataFrame(rxHarpDataFrame);
                motionData = [motionData; frameData];
                timeData = [timeData; frameTimestamp];
                %              motionData = [motionData;ParseHarpDataFrame(rxHarpDataFrame)];
                if framesReceived == 0
                    tic
                end
                framesReceived = framesReceived + 1;
            end
        end
        
        framesReceived
        
        
        % ======= Process data here =======
        %need to filter data, generate z.GA, x.accel, x.Gyro, log(TotalBA)
        %neeed to generate histogram based on features
        %need to compare feature pattern to an exemplar
        %if match criteria, trigger laser
        % for i=1:10
        trigger=0;
        motionData = double(motionData);
        runset(rscount:(rscount+framewinsize-1),:)=motionData;
        timeset(tscount:(tscount+framewinsize-1),1)=timeData;
        
        [trigger, outHistset state]=OnlineProcessMotionDataEmdGroupZirong51619RevFeat2(motionData,ProcessInput, Library, targetcluster, outHistset,state,oHcount);       % UPDATED REVERSED FEATURE 2 SIGN  
        
        if trigger==1
            % Send OSC message that triggers the Laser
            SendTxDatagram(MultiPwmTxSocket, txRemoteHost, MultiPwmTxPort, TriggerLaser);
        end
        
        oHcount=oHcount+1;
        
        elapsed(epcount,1)=toc;
        
        rscount=rscount+framewinsize;
        tscount=tscount+framewinsize;
        epcount=epcount+1;
    end
    
end

%% Send OSC message to start acquisition
SendTxDatagram(WearTxSocket, txRemoteHost, WearTxPort, StopAcquisition);

%% Save results

save('expt','outHistset','runset','timeset','elapsed','targetcluster','rscount','tscount','epcount','oHcount')

%% Close both OSC sockets
CloseDatagramSocket(WearRxSocket);
CloseDatagramSocket(MultiPwmTxSocket);
CloseDatagramSocket(WearTxSocket);

