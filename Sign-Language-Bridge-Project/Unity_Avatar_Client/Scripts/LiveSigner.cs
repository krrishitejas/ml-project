using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System;

[System.Serializable]
public class MotionFrame
{
    public float[] joints; // Array of joint rotations (e.g., 60 joints * 3 Euler angles)
}

public class LiveSigner : MonoBehaviour
{
    public string serverIP = "127.0.0.1";
    public int serverPort = 65432;
    
    [Header("Avatars")]
    public GameObject maleAvatar;
    public GameObject femaleAvatar;
    
    [Header("Rigging")]
    public Transform[] boneTransforms; // Assign the active avatar's bones here dynamically or use a shared skeleton structure

    private TcpClient client;
    private NetworkStream stream;
    private Thread receiveThread;
    private bool isRunning = false;
    private Queue<MotionFrame> motionQueue = new Queue<MotionFrame>();
    private string pendingCommand = "";

    void Start()
    {
        // Default to Male
        if (maleAvatar != null) maleAvatar.SetActive(true);
        if (femaleAvatar != null) femaleAvatar.SetActive(false);
        
        ConnectToServer();
    }

    void ConnectToServer()
    {
        try
        {
            client = new TcpClient(serverIP, serverPort);
            stream = client.GetStream();
            isRunning = true;
            receiveThread = new Thread(ReceiveData);
            receiveThread.Start();
            Debug.Log("Connected to Python Signer Server.");
        }
        catch (Exception e)
        {
            Debug.LogError("Connection failed: " + e.Message);
        }
    }

    void ReceiveData()
    {
        byte[] buffer = new byte[4096];
        while (isRunning)
        {
            try
            {
                if (stream.DataAvailable)
                {
                    int bytesRead = stream.Read(buffer, 0, buffer.Length);
                    string message = Encoding.UTF8.GetString(buffer, 0, bytesRead);
                    
                    // Check for commands
                    if (message.Contains("CMD_AVATAR_MALE"))
                    {
                        pendingCommand = "MALE";
                    }
                    else if (message.Contains("CMD_AVATAR_FEMALE"))
                    {
                        pendingCommand = "FEMALE";
                    }
                    else
                    {
                        // Parse Motion Data
                        try 
                        {
                            MotionFrame frame = JsonUtility.FromJson<MotionFrame>(message);
                            lock (motionQueue)
                            {
                                motionQueue.Enqueue(frame);
                            }
                        }
                        catch (Exception jsonEx)
                        {
                            // Ignore partial fragments
                        }
                    }
                }
            }
            catch (Exception e)
            {
                Debug.LogError("Socket Error: " + e.Message);
                isRunning = false;
            }
        }
    }

    void Update()
    {
        // Handle Commands on Main Thread
        if (pendingCommand != "")
        {
            if (pendingCommand == "MALE")
            {
                if (maleAvatar) maleAvatar.SetActive(true);
                if (femaleAvatar) femaleAvatar.SetActive(false);
                // ideally re-assign boneTransforms here to the male rig
            }
            else if (pendingCommand == "FEMALE")
            {
                if (maleAvatar) maleAvatar.SetActive(false);
                if (femaleAvatar) femaleAvatar.SetActive(true);
                // ideally re-assign boneTransforms here to the female rig
            }
            pendingCommand = "";
        }

        lock (motionQueue)
        {
            if (motionQueue.Count > 0)
            {
                MotionFrame frame = motionQueue.Dequeue();
                ApplyPose(frame);
            }
        }
    }

    void ApplyPose(MotionFrame frame)
    {
        if (frame.joints == null || boneTransforms == null) return;

        int jointIndex = 0;
        for (int i = 0; i < boneTransforms.Length; i++)
        {
            if (jointIndex + 2 < frame.joints.Length)
            {
                float x = frame.joints[jointIndex];
                float y = frame.joints[jointIndex + 1];
                float z = frame.joints[jointIndex + 2];
                
                // Apply rotation
                if (boneTransforms[i] != null)
                {
                    boneTransforms[i].localEulerAngles = new Vector3(x, y, z);
                }
                jointIndex += 3;
            }
        }
    }

    void OnApplicationQuit()
    {
        isRunning = false;
        if (receiveThread != null) receiveThread.Abort();
        if (client != null) client.Close();
    }
}
