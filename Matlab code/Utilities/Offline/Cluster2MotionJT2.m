function [AccTrunc34trunc] = Cluster2MotionJT2(pairedextractedacced,fileid, Clusters)
%version 2. Takes into account the timestamps to give each cluster point a
%timestamp and accurate frame attribution
%assign pulse to closest acc/gyro data point
%need to make this faster
%fileid=1

pulsetime=[];
motiontime=[];
pulsetime=pairedextractedacced(fileid).framecorrpulsetime+pairedextractedacced(fileid).pulsetime(1,1);  % makes this pulse time taking into account frame loss
motiontime=pairedextractedacced(fileid).motiontime;

count=1
AccTrunc34trunc=zeros(length(motiontime),1);
for i=1:length(pulsetime)
    fun=motiontime(:,1)-pulsetime(i,1);
    fun(fun<0)=NaN;
    [funvalue funrow]=min(fun);
    if AccTrunc34trunc(funrow,1) > 0 
        AccTrunc34trunc(funrow,1)=AccTrunc34trunc(funrow,1)+1;
    elseif AccTrunc34trunc(funrow,1) ==0    
        AccTrunc34trunc(funrow,1)=1;    
    end
    count=count+1
end
            
%assigning frame number to acc data point
lastframecount=0
lastframecountno=0
AccTrunc34trunc(:,2:4)=zeros;
AccTrunc34trunc(:,3)=pairedextractedacced(fileid).motiontime(1:end);
AccTrunc34trunc(:,4)=Clusters.dataPoints;
for i=1:length(AccTrunc34trunc)
    if AccTrunc34trunc(i,1)>=1
        AccTrunc34trunc(i,2)=lastframecount+AccTrunc34trunc(i,1);
        lastframecount=lastframecount+AccTrunc34trunc(i,1)
    elseif AccTrunc34trunc(i,1)==0
        AccTrunc34trunc(i,2)==0;
        lastframecountno=lastframecountno+1
    end
end
