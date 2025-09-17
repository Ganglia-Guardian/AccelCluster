function [socket] = OpenTxDatagramSocket()
%OPENTXDATAGRAMSOCKET Opens a UDP socket to send Datagrams.

% Code borrowed from O'Reilly Learning Java, edition 2, chapter 12.
import java.io.*
import java.net.DatagramSocket
import java.net.DatagramPacket
import java.net.InetAddress

% Open socket
socket = DatagramSocket;
socket.setReuseAddress(1);

end

