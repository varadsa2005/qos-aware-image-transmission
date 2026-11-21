
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/applications-module.h"
#include "ns3/flow-monitor-module.h"

#include <iostream>
#include <iomanip>
#include <string>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("QosScenarioSimulation");

int main(int argc, char *argv[])
{
    // ------------------------------------------------
    // 1. CONFIGURATION
    // ------------------------------------------------

    std::string scenario = "good";

    CommandLine cmd(__FILE__);
    cmd.AddValue("scenario",
                 "Network scenario: good, moderate, or poor",
                 scenario);
    cmd.Parse(argc, argv);

    double bandwidthMbps;
    double delayMs;
    double packetLossProbability;

    if (scenario == "good")
    {
        bandwidthMbps = 10.0;
        delayMs = 10.0;
        packetLossProbability = 0.001;
    }
    else if (scenario == "moderate")
    {
        bandwidthMbps = 2.0;
        delayMs = 50.0;
        packetLossProbability = 0.02;
    }
    else if (scenario == "poor")
    {
        bandwidthMbps = 0.5;
        delayMs = 100.0;
        packetLossProbability = 0.05;
    }
    else
    {
        NS_FATAL_ERROR(
            "Invalid scenario. Use good, moderate, or poor."
        );
    }

    // ------------------------------------------------
    // 2. CREATE TWO NODES
    // ------------------------------------------------

    NodeContainer nodes;
    nodes.Create(2);

    // ------------------------------------------------
    // 3. CONFIGURE CONTROLLED NETWORK BOTTLENECK
    // ------------------------------------------------

    PointToPointHelper pointToPoint;

    // Explicit queue configuration: DropTail, maximum 100 packets.
    pointToPoint.SetQueue(
        "ns3::DropTailQueue",
        "MaxSize",
        StringValue("100p")
    );

    pointToPoint.SetDeviceAttribute(
        "DataRate",
        DataRateValue(
            DataRate(std::to_string(bandwidthMbps) + "Mbps")
        )
    );

    pointToPoint.SetChannelAttribute(
        "Delay",
        TimeValue(MilliSeconds(delayMs))
    );

    NetDeviceContainer devices =
        pointToPoint.Install(nodes);

    // ------------------------------------------------
    // 4. CONFIGURE PACKET ERROR MODEL
    // ------------------------------------------------

    Ptr<RateErrorModel> errorModel =
        CreateObject<RateErrorModel>();

    errorModel->SetUnit(
        RateErrorModel::ERROR_UNIT_PACKET
    );

    errorModel->SetRate(packetLossProbability);

    devices.Get(1)->SetAttribute(
        "ReceiveErrorModel",
        PointerValue(errorModel)
    );

    // ------------------------------------------------
    // 5. INSTALL INTERNET STACK
    // ------------------------------------------------

    InternetStackHelper internet;
    internet.Install(nodes);

    // ------------------------------------------------
    // 6. ASSIGN IP ADDRESSES
    // ------------------------------------------------

    Ipv4AddressHelper address;

    address.SetBase(
        "10.1.1.0",
        "255.255.255.0"
    );

    Ipv4InterfaceContainer interfaces =
        address.Assign(devices);

    // ------------------------------------------------
    // 7. CONFIGURE UDP SERVER
    // ------------------------------------------------

    uint16_t port = 5000;

    UdpServerHelper server(port);

    ApplicationContainer serverApp =
        server.Install(nodes.Get(1));

    serverApp.Start(Seconds(0.5));
    serverApp.Stop(Seconds(30.0));

    // ------------------------------------------------
    // 8. CONFIGURE UDP CLIENT
    // ------------------------------------------------

    UdpClientHelper client(
        interfaces.GetAddress(1),
        port
    );

    client.SetAttribute(
        "MaxPackets",
        UintegerValue(1000)
    );

    // 1 ms interval = 1000 packets per second.
    client.SetAttribute(
        "Interval",
        TimeValue(MilliSeconds(1))
    );

    client.SetAttribute(
        "PacketSize",
        UintegerValue(1024)
    );

    ApplicationContainer clientApp =
        client.Install(nodes.Get(0));

    clientApp.Start(Seconds(1.0));
    clientApp.Stop(Seconds(3.0));

    // ------------------------------------------------
    // 9. ENABLE FLOW MONITOR
    // ------------------------------------------------

    FlowMonitorHelper flowHelper;

    Ptr<FlowMonitor> monitor =
        flowHelper.InstallAll();

    // ------------------------------------------------
    // 10. RUN SIMULATION
    // ------------------------------------------------

    Simulator::Stop(Seconds(30.0));

    Simulator::Run();

    // ------------------------------------------------
    // 11. COLLECT RESULTS
    // ------------------------------------------------

    monitor->CheckForLostPackets();

    FlowMonitor::FlowStatsContainer stats =
        monitor->GetFlowStats();

    std::cout << std::fixed << std::setprecision(4);

    std::cout << "\n====================================\n";
    std::cout << "       QOS NETWORK SCENARIO\n";
    std::cout << "====================================\n";

    std::cout << "Scenario: " << scenario << "\n";
    std::cout << "Bandwidth: " << bandwidthMbps << " Mbps\n";
    std::cout << "Added link delay: " << delayMs << " ms\n";
    std::cout << "Configured packet error probability: "
              << packetLossProbability * 100.0 << " %\n";

    std::cout << "\n===== APPLICATION RESULTS =====\n";

    for (const auto &flow : stats)
    {
        const FlowMonitor::FlowStats &flowStats =
            flow.second;

        if (flowStats.txPackets == 0)
        {
            continue;
        }

        double pdr =
            100.0 * flowStats.rxPackets /
            flowStats.txPackets;

        double plr =
            100.0 * (flowStats.txPackets -
                     flowStats.rxPackets) /
            flowStats.txPackets;

        double averageDelayMs = 0.0;

        if (flowStats.rxPackets > 0)
        {
            averageDelayMs =
                1000.0 * flowStats.delaySum.GetSeconds() /
                flowStats.rxPackets;
        }

        double averageJitterMs = 0.0;

        if (flowStats.rxPackets > 1)
        {
            averageJitterMs =
                1000.0 * flowStats.jitterSum.GetSeconds() /
                (flowStats.rxPackets - 1);
        }

        double throughputMbps = 0.0;

        double duration =
            (flowStats.timeLastRxPacket -
             flowStats.timeFirstTxPacket).GetSeconds();

        if (duration > 0 && flowStats.rxPackets > 0)
        {
            throughputMbps =
                flowStats.rxBytes * 8.0 /
                duration / 1000000.0;
        }

        std::cout << "Flow ID: "
                  << flow.first << "\n";

        std::cout << "Packets transmitted: "
                  << flowStats.txPackets << "\n";

        std::cout << "Packets received: "
                  << flowStats.rxPackets << "\n";

        std::cout << "Packets lost: "
                  << flowStats.lostPackets << "\n";

        std::cout << "Packet Delivery Ratio: "
                  << pdr << " %\n";

        std::cout << "Packet Loss Ratio: "
                  << plr << " %\n";

        std::cout << "Average Delay: "
                  << averageDelayMs << " ms\n";

        std::cout << "Average Jitter: "
                  << averageJitterMs << " ms\n";

        std::cout << "Throughput: "
                  << throughputMbps << " Mbps\n";
    }

    std::cout << "====================================\n";

    // ------------------------------------------------
    // 12. CLEANUP
    // ------------------------------------------------

    Simulator::Destroy();

    return 0;
}
