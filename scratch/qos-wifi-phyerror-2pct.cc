
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/wifi-module.h"
#include "ns3/mobility-module.h"
#include "ns3/applications-module.h"
#include "ns3/flow-monitor-module.h"

#include <iostream>
#include <iomanip>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("QosWifiSimulation");

int main(int argc, char *argv[])
{
    // 1. Create two wireless nodes
    NodeContainer nodes;
    nodes.Create(2);

    // 2. Configure Wi-Fi
    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211g);

    wifi.SetRemoteStationManager(
    "ns3::ConstantRateWifiManager",
    "DataMode", StringValue("ErpOfdmRate6Mbps"),
    "ControlMode", StringValue("ErpOfdmRate6Mbps")
);

    YansWifiChannelHelper channel =
        YansWifiChannelHelper::Default();

    YansWifiPhyHelper phy;
    phy.SetChannel(channel.Create());

    WifiMacHelper mac;
    mac.SetType("ns3::AdhocWifiMac");

    NetDeviceContainer devices =
        wifi.Install(phy, mac, nodes);
    // Configure packet error model on receiver
Ptr<RateErrorModel> errorModel =
    CreateObject<RateErrorModel>();

errorModel->SetUnit(RateErrorModel::ERROR_UNIT_PACKET);
errorModel->SetRate(0.02);

devices.Get(1)->GetObject<WifiNetDevice>()
    ->GetPhy(0)->SetPostReceptionErrorModel(errorModel);

    // 3. Set stationary positions
    MobilityHelper mobility;
    mobility.SetMobilityModel(
        "ns3::ConstantPositionMobilityModel"
    );
    mobility.Install(nodes);

    // 4. Install Internet stack
    InternetStackHelper internet;
    internet.Install(nodes);

    // 5. Assign IP addresses
    Ipv4AddressHelper address;
    address.SetBase("10.1.1.0", "255.255.255.0");

    Ipv4InterfaceContainer interfaces =
        address.Assign(devices);

    // 6. Configure UDP receiver
    uint16_t port = 5000;

    UdpServerHelper server(port);

    ApplicationContainer serverApp =
        server.Install(nodes.Get(1));

    serverApp.Start(Seconds(1.0));
    serverApp.Stop(Seconds(12.5));

    // 7. Configure UDP sender
    UdpClientHelper client(
        interfaces.GetAddress(1), port
    );

    client.SetAttribute(
        "MaxPackets", UintegerValue(100)
    );

    client.SetAttribute(
        "Interval", TimeValue(MilliSeconds(100))
    );

    client.SetAttribute(
        "PacketSize", UintegerValue(1024)
    );

    ApplicationContainer clientApp =
        client.Install(nodes.Get(0));

    clientApp.Start(Seconds(2.0));
    clientApp.Stop(Seconds(12.0));

    // 8. Enable FlowMonitor
    FlowMonitorHelper flowHelper;

    Ptr<FlowMonitor> monitor =
        flowHelper.InstallAll();

    // 9. Run simulation
    Simulator::Stop(Seconds(13.0));
    Simulator::Run();

    // 10. Collect FlowMonitor statistics
    monitor->CheckForLostPackets();

    FlowMonitor::FlowStatsContainer stats =
        monitor->GetFlowStats();

    std::cout << std::fixed << std::setprecision(4);

    std::cout << "\n===== QOS WIFI SIMULATION RESULTS =====\n";

    for (const auto &flow : stats)
    {
        const FlowMonitor::FlowStats &flowStats =
            flow.second;

        if (flowStats.rxPackets == 0)
        {
            std::cout << "No packets received for this flow.\n";
            continue;
        }

        double packetDeliveryRatio =
            100.0 * flowStats.rxPackets /
            flowStats.txPackets;

        double packetLossRatio =
            100.0 * (flowStats.txPackets -
                     flowStats.rxPackets) /
            flowStats.txPackets;

        double averageDelayMs =
            1000.0 * flowStats.delaySum.GetSeconds() /
            flowStats.rxPackets;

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

        if (duration > 0)
        {
            throughputMbps =
                flowStats.rxBytes * 8.0 /
                duration / 1000000.0;
        }

        std::cout << "\nFlow ID: "
                  << flow.first << "\n";

        std::cout << "Packets transmitted: "
                  << flowStats.txPackets << "\n";

        std::cout << "Packets received: "
                  << flowStats.rxPackets << "\n";

        std::cout << "Packets lost: "
                  << flowStats.lostPackets << "\n";

        std::cout << "Packet Delivery Ratio: "
                  << packetDeliveryRatio << " %\n";

        std::cout << "Packet Loss Ratio: "
                  << packetLossRatio << " %\n";

        std::cout << "Average Delay: "
                  << averageDelayMs << " ms\n";

        std::cout << "Average Jitter: "
                  << averageJitterMs << " ms\n";

        std::cout << "Throughput: "
                  << throughputMbps << " Mbps\n";
    }

    // 11. Destroy simulation
    Simulator::Destroy();

    return 0;
}
