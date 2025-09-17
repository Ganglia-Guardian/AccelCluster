function [] = SendTxDatagram(socket, remoteHost, port, message)
%SENDTXDATAGRAM Sends a Datagram.

% Code borrowed from O'Reilly Learning Java, edition 2, chapter 12.
import java.io.*
import java.net.DatagramSocket
import java.net.DatagramPacket
import java.net.InetAddress

address = InetAddress.getByName(remoteHost);
txPacket = DatagramPacket(message, length(message), address, port);
socket.send(txPacket);

end



