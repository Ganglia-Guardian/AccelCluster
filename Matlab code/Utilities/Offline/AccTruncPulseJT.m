function [extractedcsv, fullname] = AccTruncPulseJT(importedcsv,list)
% modified verrion to TS the optogenetic trigger and sync it with motion
% data, replace AccTrunc35 (number 35) the actual optogenetic trigger  - Zirong Feb13rd19
%have importedcsv file loaded

% %To extract file
%list = [1 2 3 4 5];%array list of files to extract from importedcsv

extractedcsv=struct('name',{},'csv',{},'truncmotiondata',{},'motiontime',{},'accxyz',{},'gyroxyz',{},'magxyz',{},'motioncounter',{},'folderOrigin',{},'pulsetime',{},'pulse',{},'strobetime',{},'strobe',{})
for m=1:length(list)
    extractedcsv(m).name=importedcsv(list(1,m)).name;
    extractedcsv(m).csv=importedcsv(list(1,m)).csv;
    DataCell={extractedcsv(m).csv};
    FullCSV = importedcsv(list(1,m)).full_sized;
    FullTrunc34 = FullCSV{:,2} == 34;
    for j=1:length(DataCell(:,1))
         AccTrunc37=[];
         AccTrunc34=[];
         AccTrunc35=[];  %extract timestamp of optogenetic stim, register 8 - to process ZG`s optogenetic experiments 
%          AccTrunc55=[];  %extract timestamp of optogenetic stim, register 8 - to process ZG`s optogenetic experiments 

    for i=1:length(DataCell(1,:))   
       
        AccTrunc34=cell2mat(DataCell(j,i)); %pull out array from datacell
        AccTrunc37=AccTrunc34;
        AccTrunc35=AccTrunc34; % - to process ZG`s optogenetic experiments, update here according to the number from individual basestation 
%         AccTrunc55=AccTrunc34; % - to process ZG`s optogenetic experiments 

        %remove rows with first column not 3
        AccTrunc34(any(AccTrunc34(:,1)~=3,2),:)=[]; %gives trunacted dataset with register 34 rows pulled out
        AccTrunc37(any(AccTrunc37(:,1)~=3,2),:)=[]; %gives trunacted dataset with register 37 rows pulled out
        AccTrunc35(any(AccTrunc35(:,1)~=3,2),:)=[]; %gives trunacted dataset with register 35 rows pulled out
%         AccTrunc55(any(AccTrunc55(:,1)~=3,2),:)=[]; %gives trunacted dataset with register 55 rows pulled out        
        %remove rows with registers not 34
        AccTrunc34(any(AccTrunc34(:,2)~=34,2),:)=[]; %gives trunacted dataset with register 34 rows pulled out
        
        %remove rows with registers not 37 (pulses)
        AccTrunc37(any(AccTrunc37(:,2)~=37,2),:)=[]; %gives trunacted dataset with register 37 rows pulled out
        
        %remove rows with registers not 8 (optogenetic stim)
        AccTrunc35(any(AccTrunc35(:,2)~=35,2),:)=[]; %gives trunacted dataset with register 8 rows pulled out - to process ZG`s optogenetic experiments 
%         AccTrunc55(any(AccTrunc55(:,2)~=55,2),:)=[]; %gives trunacted dataset with register 8 rows pulled out - to process ZG`s optogenetic experiments 


        %enter into structure
        extractedcsv(m).truncmotiondata=AccTrunc34; %retain whole truncted data format of register 34
        extractedcsv(m).motiontime=AccTrunc34(:,3); %extract timestamp of motion data register 34
        extractedcsv(m).accxyz=AccTrunc34(:,4:6); %extract acc xyz of motion data register 34
        extractedcsv(m).gyroxyz=AccTrunc34(:,7:9); %extract gyro xyz of motion data register 34        
        extractedcsv(m).magxyz=AccTrunc34(:,10:12); %extract mag xyz of motion data register 34
        extractedcsv(m).motioncounter=AccTrunc34(:,13); %extract counter of motion data register 34
        extractedcsv(m).folderOrigin=FullCSV{FullTrunc34,14}; %Hadent 9/10/2025 - Added folder name for easier access
        extractedcsv(m).pulsetime=AccTrunc37(:,3); %extract timestamp of pulse register 37
        extractedcsv(m).pulse=AccTrunc37(:,4); %extract pulse data register 37
        extractedcsv(m).optoTS=AccTrunc35(:,3); %extract timestamp of optogenetic stim register 8 - to process ZG`s optogenetic experiments 
        extractedcsv(m).pulse=AccTrunc35(:,4); %extract pulse data register 35
%         extractedcsv(m).optoTS=AccTrunc55(:,3); %extract timestamp of optogenetic stim register 8 - to process ZG`s optogenetic experiments 
%         extractedcsv(m).pulse=AccTrunc55(:,4); %extract pulse data register 55
    end
    end

end

file = pwd;
[filepath,name,ext] = fileparts(file)
name(~ismember(name,['A':'Z' 'a':'z' '0':'9'])) = '';  %# Remove characters using ismember
addedname='extracteddata';
fullname=strcat(name,addedname);
save(fullname,'extractedcsv','-v7.3' );
savedext='.mat';
savedname=strcat(fullname,savedext);
load(savedname)

%       str = [extractedcsv(m).name];   %# A sample string
%       save(str,'extractedcsv')
    
    
%% naming filename into variables (incomplete)    
%     str = [importedcsv(list(i)).name];   %# A sample string
%     str(~ismember(str,['A':'Z' 'a':'z' '0':'9'])) = '';  %# Remove characters using ismember
    
                                   
