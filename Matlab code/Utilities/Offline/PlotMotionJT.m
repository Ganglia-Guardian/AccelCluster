function PlotMotionJT(pairedextractedacced, rows)
%rows=1 gives acc data
%rows=2 gives acc + gyro data
%rows=3 gives acc + gyro + countloss data


rows = 3;
columns = 1;

for i=1:sum(~cellfun(@isempty,{pairedextractedacced.name}))
    if rows==1
    figure
    plot(pairedextractedacced(i).motiontime, pairedextractedacced(i).accxyz(:,1),'r')
    hold on
    plot(pairedextractedacced(i).motiontime, pairedextractedacced(i).accxyz(:,2),'g')
    hold on
    plot(pairedextractedacced(i).motiontime, pairedextractedacced(i).accxyz(:,3),'b')
    title('AccXYZ-RGB')
    end
    
    if rows==2
    figure
    subtightplot(rows,columns,1,[0.08 0.01],[],[])
    plot(pairedextractedacced(i).motiontime, pairedextractedacced(i).accxyz(:,1),'r')
    hold on
    subtightplot(rows,columns,1,[0.08 0.01],[],[])
    plot(pairedextractedacced(i).motiontime, pairedextractedacced(i).accxyz(:,2),'g')
    hold on
    subtightplot(rows,columns,1,[0.08 0.01],[],[])
    plot(pairedextractedacced(i).motiontime, pairedextractedacced(i).accxyz(:,3),'b')
    title('AccXYZ-RGB')

    
    subtightplot(rows,columns,2,[0.08 0.01],[],[])
    plot(pairedextractedacced(i).motiontime, pairedextractedacced(i).gyroxyz(:,1),'r')
    hold on
    subtightplot(rows,columns,2,[0.08 0.01],[],[])
    plot(pairedextractedacced(i).motiontime, pairedextractedacced(i).gyroxyz(:,2),'g')
    hold on
    subtightplot(rows,columns,2,[0.08 0.01],[],[])
    plot(pairedextractedacced(i).motiontime, pairedextractedacced(i).gyroxyz(:,3),'b')
    title('GyroXYZ-RGB')
    end
    
    if rows==3
    figure
    subtightplot(rows,columns,1,[0.08 0.01],[],[])
    plot(pairedextractedacced(i).motiontime, pairedextractedacced(i).accxyz(:,1),'r')
    hold on
    subtightplot(rows,columns,1,[0.08 0.01],[],[])
    plot(pairedextractedacced(i).motiontime, pairedextractedacced(i).accxyz(:,2),'g')
    hold on
    subtightplot(rows,columns,1,[0.08 0.01],[],[])
    plot(pairedextractedacced(i).motiontime, pairedextractedacced(i).accxyz(:,3),'b')
    title('AccXYZ-RGB')

    
    subtightplot(rows,columns,2,[0.08 0.01],[],[])
    plot(pairedextractedacced(i).motiontime, pairedextractedacced(i).gyroxyz(:,1),'r')
    hold on
    subtightplot(rows,columns,2,[0.08 0.01],[],[])
    plot(pairedextractedacced(i).motiontime, pairedextractedacced(i).gyroxyz(:,2),'g')
    hold on
    subtightplot(rows,columns,2,[0.08 0.01],[],[])
    plot(pairedextractedacced(i).motiontime, pairedextractedacced(i).gyroxyz(:,3),'b')
    title('GyroXYZ-RGB')
    
    hold on
    subtightplot(rows,columns,3,[0.08 0.01],[],[])
    plot(pairedextractedacced(i).motiontime(1:(end-1)), pairedextractedacced(i).correcteddiff(:,1),'b')
    title('DataLoss')

    end
    
end

