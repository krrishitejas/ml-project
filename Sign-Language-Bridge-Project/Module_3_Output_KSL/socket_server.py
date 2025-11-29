import socket
import time
import json
import math

class UnitySocketServer:
    def __init__(self, host='127.0.0.1', port=65432):
        self.host = host
        self.port = port
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen()
        print(f"Server listening on {self.host}:{self.port}")

    def start(self):
        print("Waiting for Unity client...")
        self.conn, addr = self.server_socket.accept()
        print(f"Connected by {addr}")
        
    def send_motion(self, data):
        if hasattr(self, 'conn') and self.conn:
            try:
                message = json.dumps(data).encode('utf-8')
                self.conn.sendall(message)
            except (ConnectionResetError, BrokenPipeError):
                print("Client disconnected.")
                self.conn = None

    def send_command(self, command):
        """
        Send a command string to Unity (e.g., CMD_AVATAR_MALE).
        """
        if hasattr(self, 'conn') and self.conn:
            try:
                print(f"Sending command: {command}")
                self.conn.sendall(command.encode('utf-8'))
            except (ConnectionResetError, BrokenPipeError):
                print("Client disconnected.")
                self.conn = None

    def close(self):
        if hasattr(self, 'conn') and self.conn:
            self.conn.close()
        self.server_socket.close()

    def _get_next_motion_frame(self):
        # Generate dummy rotation data for 54 joints * 3 axes = 162 floats
        # In a real scenario, this would be one frame from the MDM output
        import random
        # Simple sine wave animation for testing
        t = time.time()
        joints = [math.sin(t + i*0.1) * 15.0 for i in range(162)] # +/- 15 degrees
        return {"joints": joints} 

if __name__ == "__main__":
    server = UnitySocketServer()
    # server.start() # Uncomment to run
    print("Socket Server initialized. Run start() to begin listening.")
