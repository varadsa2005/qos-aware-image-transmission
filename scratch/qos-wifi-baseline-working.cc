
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

// ===== TRACE COUNTERS =====

uint32_t phyRxDropCount = 0;
uint32_t phyRxEndCount = 0;
uint32_t rxErrorCount = 0;
uint32_t macTxDataFailedCount = 0;
uint32_t macTxFinalDataFailedCount = 0;

// Successful PHY reception
void PhyRxEnd(Ptr<const Packet> packet)
{
    phyRxEndCount++;
}

// PHY reception drop
void PhyRxDrop(
    Ptr<const Packet> packet,
    WifiPhyRxfailureReason reason)
{
    phyRxDropCount++;
}

// Failed PSDU reception
void RxError(Ptr<const Packet> packet, double snr)
{
    rxErrorCount++;
}

// MAC transmission failure
void MacTxDataFailed(Mac48Address address)
{
    macTxDataFailedCount++;
}

// MAC final transmission failure
void MacTxFinalDataFailed(Mac48Address address)
{
    macTxFinalDataFailedCount++;
}

int main(int argc, char *argv[])
{
    CommandLine cmd(__FILE__);
    cmd.Parse(argc, argv);

    // Your existing code continues here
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

    // 3. Connect Wi-Fi traces

    for (uint32_t i = 0; i < devices.GetN(); i++)
    {
        Ptr<WifiNetDevice> wifiDevice =
            DynamicCast<WifiNetDevice>(devices.Get(i));

        bool phyEndConnected =
            wifiDevice->GetPhy()->TraceConnectWithoutContext(
                "PhyRxEnd",
                MakeCallback(&PhyRxEnd)
            );

        NS_ABORT_MSG_IF(
            !phyEndConnected,
            "Could not connect PhyRxEnd"
        );

        bool phyDropConnected =
            wifiDevice->GetPhy()->TraceConnectWithoutContext(
                "PhyRxDrop",
                MakeCallback(&PhyRxDrop)
            );

        NS_ABORT_MSG_IF(
            !phyDropConnected,
            "Could not connect PhyRxDrop"
        );

        bool macFailedConnected =
            wifiDevice->GetRemoteStationManager()
                ->TraceConnectWithoutContext(
                    "MacTxDataFailed",
                    MakeCallback(&MacTxDataFailed)
                );

        NS_ABORT_MSG_IF(
            !macFailedConnected,
            "Could not connect MacTxDataFailed"
        );

        bool macFinalFailedConnected =
            wifiDevice->GetRemoteStationManager()
                ->TraceConnectWithoutContext(
                    "MacTxFinalDataFailed",
                    MakeCallback(&MacTxFinalDataFailed)
                );

        NS_ABORT_MSG_IF(
            !macFinalFailedConnected,
            "Could not connect MacTxFinalDataFailed"
        );
    }

    // 4. Connect RxError trace on receiver

    Ptr<WifiNetDevice> receiverDevice =
        DynamicCast<WifiNetDevice>(devices.Get(1));

    bool rxErrorConnected =
        receiverDevice->GetPhy()->GetState()
            ->TraceConnectWithoutContext(
                "RxError",
                MakeCallback(&RxError)
            );

    NS_ABORT_MSG_IF(
        !rxErrorConnected,
        "Could not connect RxError trace"
    );

    // 5. Configure 2% packet error model on receiver

    Ptr<RateErrorModel> errorModel =
        CreateObject<RateErrorModel>();

    errorModel->SetUnit(
        RateErrorModel::ERROR_UNIT_PACKET
    );

    errorModel->SetRate(0.02);

    receiverDevice->GetPhy()
        ->SetPostReceptionErrorModel(errorModel);

    // 6. Set stationary positions

    MobilityHelper mobility;

    mobility.SetMobilityModel(
        "ns3::ConstantPositionMobilityModel"
    );

    mobility.Install(nodes);

    // 7. Install Internet stack

    InternetStackHelper internet;
    internet.Install(nodes);

    // 8. Assign IP addresses

    Ipv4AddressHelper address;

    address.SetBase(
        "10.1.1.0",
        "255.255.255.0"
    );

    Ipv4InterfaceContainer interfaces =
        address.Assign(devices);

    // 9. Configure UDP receiver

    uint16_t port = 5000;

    UdpServerHelper server(port);

    ApplicationContainer serverApp =
        server.Install(nodes.Get(1));

    serverApp.Start(Seconds(1.0));
    serverApp.Stop(Seconds(103.5));

    // 10. Configure UDP sender

    UdpClientHelper client(
        interfaces.GetAddress(1),
        port
    );

    client.SetAttribute(
        "MaxPackets",
        UintegerValue(1000)
    );

    client.SetAttribute(
        "Interval",
        TimeValue(MilliSeconds(100))
    );

    client.SetAttribute(
        "PacketSize",
        UintegerValue(1024)
    );

    ApplicationContainer clientApp =
        client.Install(nodes.Get(0));

    clientApp.Start(Seconds(2.0));
    clientApp.Stop(Seconds(103.0));

    // 11. Enable FlowMonitor

    FlowMonitorHelper flowHelper;

    Ptr<FlowMonitor> monitor =
        flowHelper.InstallAll();

    // 12. Run simulation

    Simulator::Stop(Seconds(104.0));

    Simulator::Run();

    // 13. Collect FlowMonitor statistics

    monitor->CheckForLostPackets();

    FlowMonitor::FlowStatsContainer stats =
        monitor->GetFlowStats();

    std::cout << std::fixed << std::setprecision(4);

    std::cout << "\n===== QOS WIFI SIMULATION RESULTS =====\n";

    // PHY and MAC diagnostic results

    std::cout << "\n===== WIFI TRACE RESULTS =====\n";

    std::cout << "Successful PHY receptions: "
              << phyRxEndCount << "\n";

    std::cout << "PHY reception drops: "
              << phyRxDropCount << "\n";

    std::cout << "Failed PSDU receptions (RxError): "
              << rxErrorCount << "\n";

    std::cout << "MAC transmission failures: "
              << macTxDataFailedCount << "\n";

    std::cout << "MAC final transmission failures: "
              << macTxFinalDataFailedCount << "\n";

    // Application-level results

    for (const auto &flow : stats)
    {
        const FlowMonitor::FlowStats &flowStats =
            flow.second;

        if (flowStats.txPackets == 0)
        {
            continue;
        }

        double packetDeliveryRatio =
            100.0 * flowStats.rxPackets /
            flowStats.txPackets;

        double packetLossRatio =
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

        std::cout << "\n===== APPLICATION FLOW RESULTS =====\n";

        std::cout << "Flow ID: "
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

    // 14. Destroy simulation

    Simulator::Destroy();

    return 0;
}
