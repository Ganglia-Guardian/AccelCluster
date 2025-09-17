function [pairedextractedacced] = FrameLossPulseTimeJT(pairedextractedacced)


for i=1:sum(~cellfun(@isempty,{pairedextractedacced.name})) %cellfun: Apply a function to each element in a cell array; isempty: true for an empty cell element 
    
    meddiffpulse=median(diff(pairedextractedacced(i).pulsetime));
    diffpulsecutoff=meddiffpulse-0.1*meddiffpulse; % set rule of cutoff time difference for assigning frame to pulse

    
    pairedextractedacced(i).corrpulsetime=[];
    pairedextractedacced(i).corrcamtime=[];
    
    pairedextractedacced(i).corrpulsetime=pairedextractedacced(i).pulsetime-pairedextractedacced(i).pulsetime(1,1)
    pairedextractedacced(i).corrcamtime=pairedextractedacced(i).decodedcamtimestamp-pairedextractedacced(i).decodedcamtimestamp(1,1)
    
    corrpulsetime=[];
    corrcamtime=[];
    
    corrpulsetime=pairedextractedacced(i).corrpulsetime;
    corrcamtime=pairedextractedacced(i).corrcamtime;
    
    for k=1:length(corrpulsetime(:,1))
        diffpulsecam=[];
        diffpulsecam=corrpulsetime(k,1)-corrcamtime;
        if min(abs(diffpulsecam))>diffpulsecutoff
            corrpulsetime(k,1)=-1;
        end
    end
    
    corrpulsetime(find(corrpulsetime(:,1)==-1))=[];
    pairedextractedacced(i).framecorrpulsetime=corrpulsetime;
    
%     figure
%     plot(pairedextractedacced(i).corrpulsetime,1,'r.')
%     hold on
%     plot(pairedextractedacced(i).corrcamtime,1,'go')
%     hold on
%     plot(pairedextractedacced(i).framecorrpulsetime,1,'bx')
end
