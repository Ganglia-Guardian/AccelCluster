function [extractedcsv, fullname] = AccTruncOnlyJT(importedcsv, list)

%have importedcsv file loaded

% %To extract file

extractedcsv=struct('name',{},'csv',{},'truncmotiondata',{},'motiontime',{},'accxyz',{},'gyroxyz',{},'magxyz',{},'motioncounter',{});
for m=1:length(list)
    extractedcsv(m).name=importedcsv(list(1,m)).name;
    extractedcsv(m).csv=importedcsv(list(1,m)).csv;
    DataCell={extractedcsv(m).csv};
    for j=1:length(DataCell(:,1))
         AccTrunc34=[];
   

    for i=1:length(DataCell(1,:))   
       
        AccTrunc34=cell2mat(DataCell(j,i)); %pull out array from datacell

        %remove rows with first column not 3
        AccTrunc34(any(AccTrunc34(:,1)~=3,2),:)=[]; %gives trunacted dataset with register 34 rows pulled out

        %remove rows with registers not 34
        AccTrunc34(any(AccTrunc34(:,2)~=34,2),:)=[]; %gives trunacted dataset with register 34 rows pulled out
   
        %enter into structure
        extractedcsv(m).truncmotiondata=AccTrunc34; %retain whole truncted data format of register 34
        extractedcsv(m).motiontime=AccTrunc34(:,3); %extract timestamp of motion data register 34
        extractedcsv(m).accxyz=AccTrunc34(:,4:6); %extract acc xyz of motion data register 34
        extractedcsv(m).gyroxyz=AccTrunc34(:,7:9); %extract gyro xyz of motion data register 34        
        extractedcsv(m).magxyz=AccTrunc34(:,10:12); %extract mag xyz of motion data register 34
        extractedcsv(m).motioncounter=AccTrunc34(:,13); %extract counter of motion data register 34

    end
    end

end

file = pwd;
[filepath,name,ext] = fileparts(file)
name(~ismember(name,['A':'Z' 'a':'z' '0':'9'])) = '';  %# Remove characters using ismember
addedname='extracteddata';
fullname=strcat(name,addedname);
save(fullname,'extractedcsv');
savedext='.mat';
savedname=strcat(fullname,savedext);
load(savedname)

%       str = [extractedcsv(m).name];   %# A sample string
%       save(str,'extractedcsv')
    
    
%% naming filename into variables (incomplete)    
%     str = [importedcsv(list(i)).name];   %# A sample string
%     str(~ismember(str,['A':'Z' 'a':'z' '0':'9'])) = '';  %# Remove characters using ismember
    
                                   
