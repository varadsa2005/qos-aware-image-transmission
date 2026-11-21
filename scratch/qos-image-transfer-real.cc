
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/traffic-control-module.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

using namespace ns3;

static const uint8_t DATA_PACKET = 0;
static const uint8_t ACK_PACKET = 1;
static const uint32_t HEADER_SIZE = 5;

static Ptr<Packet>
CreateMessage(uint8_t type, uint32_t sequence,
              const uint8_t* payload, uint32_t payloadSize)
{
    uint8_t header[HEADER_SIZE] = {
        type,
        static_cast<uint8_t>((sequence >> 24) & 0xff),
        static_cast<uint8_t>((sequence >> 16) & 0xff),
        static_cast<uint8_t>((sequence >> 8) & 0xff),
        static_cast<uint8_t>(sequence & 0xff)
    };

    Ptr<Packet> packet = Create<Packet>(header, HEADER_SIZE);

    if (payloadSize > 0)
        packet->AddAtEnd(Create<Packet>(payload, payloadSize));

    return packet;
}

static bool
ReadMessage(Ptr<Packet> packet, uint8_t& type, uint32_t& sequence)
{
    if (packet->GetSize() < HEADER_SIZE)
        return false;

    uint8_t h[HEADER_SIZE];
    packet->CopyData(h, HEADER_SIZE);

    type = h[0];
    sequence = (static_cast<uint32_t>(h[1]) << 24) |
               (static_cast<uint32_t>(h[2]) << 16) |
               (static_cast<uint32_t>(h[3]) << 8) |
               static_cast<uint32_t>(h[4]);

    return true;
}

class ImageReceiver
{
public:
    void Start(Ptr<Node> node, uint16_t port)
    {
        m_socket = Socket::CreateSocket(node, UdpSocketFactory::GetTypeId());
        m_socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), port));
        m_socket->SetRecvCallback(
            MakeCallback(&ImageReceiver::HandleRead, this));
    }

    void HandleRead(Ptr<Socket> socket)
    {
        Address from;

        while (Ptr<Packet> packet = socket->RecvFrom(from))
        {
            uint8_t type;
            uint32_t seq;

            if (!ReadMessage(packet, type, seq) || type != DATA_PACKET)
                continue;

            if (m_data.find(seq) == m_data.end())
            {
                packet->RemoveAtStart(HEADER_SIZE);

                uint32_t n = packet->GetSize();
                std::vector<uint8_t> bytes(n);

                if (n)
                    packet->CopyData(bytes.data(), n);

                m_data.emplace(seq, std::move(bytes));
            }

            Ptr<Packet> ack = CreateMessage(ACK_PACKET, seq, nullptr, 0);
            socket->SendTo(ack, 0, from);
        }
    }

    uint32_t Count() const
    {
        return static_cast<uint32_t>(m_data.size());
    }

    uint64_t Bytes() const
    {
        uint64_t n = 0;

        for (const auto& item : m_data)
            n += item.second.size();

        return n;
    }

    bool Write(const std::string& path, uint32_t total,
               uint64_t expected) const
    {
        if (m_data.size() != total || Bytes() != expected)
            return false;

        std::ofstream out(path, std::ios::binary);

        if (!out)
            return false;

        for (uint32_t i = 0; i < total; ++i)
        {
            auto it = m_data.find(i);

            if (it == m_data.end())
                return false;

            const auto& bytes = it->second;

            if (!bytes.empty())
                out.write(reinterpret_cast<const char*>(bytes.data()),
                          static_cast<std::streamsize>(bytes.size()));

            if (!out)
                return false;
        }

        out.close();
        return out.good();
    }

private:
    Ptr<Socket> m_socket;
    std::map<uint32_t, std::vector<uint8_t>> m_data;
};

class ImageSender
{
public:
    void Start(Ptr<Node> node, Ipv4Address dest, uint16_t port,
               const std::vector<uint8_t>& data, uint32_t payload,
               uint32_t retries, double timeoutMs)
    {
        m_data = data;
        m_payload = payload;

        m_total = static_cast<uint32_t>(
            (m_data.size() + payload - 1) / payload);

        m_maxRetries = retries;
        m_timeout = MilliSeconds(timeoutMs);

        m_socket = Socket::CreateSocket(node, UdpSocketFactory::GetTypeId());
        m_socket->Bind();
        m_socket->Connect(InetSocketAddress(dest, port));

        m_socket->SetRecvCallback(
            MakeCallback(&ImageSender::HandleAck, this));

        m_start = Simulator::Now();

        Simulator::ScheduleNow(&ImageSender::SendCurrent, this);
    }

    void SendCurrent()
    {
        if (m_seq >= m_total)
        {
            m_complete = true;
            m_end = Simulator::Now();
            return;
        }

        uint64_t offset = static_cast<uint64_t>(m_seq) * m_payload;

        uint32_t n = static_cast<uint32_t>(
            std::min<uint64_t>(m_payload, m_data.size() - offset));

        Ptr<Packet> p = CreateMessage(
            DATA_PACKET, m_seq, m_data.data() + offset, n);

        m_socket->Send(p);

        ++m_sent;

        if (m_attempts > 0)
            ++m_retrans;

        ++m_attempts;
        m_waiting = true;

        m_event = Simulator::Schedule(
            m_timeout, &ImageSender::Timeout, this);
    }

    void HandleAck(Ptr<Socket> socket)
    {
        while (Ptr<Packet> p = socket->Recv())
        {
            uint8_t type;
            uint32_t seq;

            if (!ReadMessage(p, type, seq) || type != ACK_PACKET)
                continue;

            if (!m_waiting || seq != m_seq)
                continue;

            Simulator::Cancel(m_event);

            m_waiting = false;
            ++m_acked;
            ++m_seq;
            m_attempts = 0;

            SendCurrent();
        }
    }

    void Timeout()
    {
        if (!m_waiting)
            return;

        m_waiting = false;

        if (m_attempts <= m_maxRetries)
            SendCurrent();
        else
        {
            m_failed = true;
            m_end = Simulator::Now();
        }
    }

    void CancelTimeout()
    {
        if (m_event.IsPending())
            Simulator::Cancel(m_event);

        m_waiting = false;
    }

    bool Complete() const { return m_complete; }

    uint32_t Total() const { return m_total; }
    uint32_t Sent() const { return m_sent; }
    uint32_t Acked() const { return m_acked; }
    uint32_t Retrans() const { return m_retrans; }

    double DurationMs() const
    {
        Time end = (m_complete || m_failed) ? m_end : Simulator::Now();

        return (end - m_start).GetSeconds() * 1000.0;
    }

private:
    Ptr<Socket> m_socket;
    EventId m_event;

    std::vector<uint8_t> m_data;

    uint32_t m_payload = 0;
    uint32_t m_total = 0;
    uint32_t m_maxRetries = 0;

    uint32_t m_seq = 0;
    uint32_t m_attempts = 0;
    uint32_t m_sent = 0;
    uint32_t m_acked = 0;
    uint32_t m_retrans = 0;

    Time m_timeout;
    Time m_start;
    Time m_end;

    bool m_waiting = false;
    bool m_complete = false;
    bool m_failed = false;
};

static std::vector<uint8_t>
ReadFile(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);

    if (!in)
        NS_FATAL_ERROR("Cannot open input file: " << path);

    return std::vector<uint8_t>(
        std::istreambuf_iterator<char>(in),
        std::istreambuf_iterator<char>());
}

static bool
SameFile(const std::string& aPath, const std::string& bPath)
{
    std::ifstream a(aPath, std::ios::binary);
    std::ifstream b(bPath, std::ios::binary);

    if (!a || !b)
        return false;

    std::vector<uint8_t> first(
        (std::istreambuf_iterator<char>(a)),
        std::istreambuf_iterator<char>());

    std::vector<uint8_t> second(
        (std::istreambuf_iterator<char>(b)),
        std::istreambuf_iterator<char>());

    return first == second;
}

int main(int argc, char* argv[])
{
    std::string scenario = "good";
    std::string input;
    std::string output = "received.jpg";

    uint32_t payload = 1024;
    uint32_t retries = 3;
    double timeoutMs = 500.0;

    // Random number generator configuration
    uint32_t seed = 12345;
    uint64_t run = 1;

    CommandLine cmd(__FILE__);

    cmd.AddValue("scenario", "good, moderate, or poor", scenario);
    cmd.AddValue("input", "Input JPEG path", input);
    cmd.AddValue("output", "Reconstructed JPEG path", output);
    cmd.AddValue("payload", "Payload bytes per packet", payload);
    cmd.AddValue("retries", "Maximum retransmissions per packet", retries);
    cmd.AddValue("timeoutMs", "ACK timeout in milliseconds", timeoutMs);

    // New arguments
    cmd.AddValue("seed", "Random number generator seed", seed);
    cmd.AddValue("run", "Random number generator run number", run);

    cmd.Parse(argc, argv);

    // Configure RNG before creating random variables
    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(run);

    if (scenario != "good" &&
        scenario != "moderate" &&
        scenario != "poor")
        NS_FATAL_ERROR("Invalid scenario");

    if (input.empty() || payload == 0 || timeoutMs <= 0)
        NS_FATAL_ERROR("Specify --input and valid payload/timeout values");

    const std::vector<uint8_t> image = ReadFile(input);

    if (image.empty())
        NS_FATAL_ERROR("Input file is empty");

    double bandwidth;
    double delay;
    double loss;

    if (scenario == "good")
        bandwidth = 10.0, delay = 10.0, loss = 0.001;
    else if (scenario == "moderate")
        bandwidth = 2.0, delay = 50.0, loss = 0.02;
    else
        bandwidth = 0.5, delay = 100.0, loss = 0.05;

    uint32_t total = static_cast<uint32_t>(
        (image.size() + payload - 1) / payload);

    NodeContainer nodes;
    nodes.Create(2);

    PointToPointHelper p2p;

    p2p.SetQueue("ns3::DropTailQueue",
                 "MaxSize", StringValue("100p"));

    p2p.SetDeviceAttribute(
        "DataRate",
        DataRateValue(DataRate(std::to_string(bandwidth) + "Mbps")));

    p2p.SetChannelAttribute(
        "Delay", TimeValue(MilliSeconds(delay)));

    NetDeviceContainer devices = p2p.Install(nodes);

    Ptr<RateErrorModel> dataError = CreateObject<RateErrorModel>();

    dataError->SetUnit(RateErrorModel::ERROR_UNIT_PACKET);
    dataError->SetRate(loss);

    // Assign a dedicated random stream to data packet errors
    int64_t dataStreams = dataError->AssignStreams(0);

    devices.Get(1)->SetAttribute(
        "ReceiveErrorModel", PointerValue(dataError));

    Ptr<RateErrorModel> ackError = CreateObject<RateErrorModel>();

    ackError->SetUnit(RateErrorModel::ERROR_UNIT_PACKET);
    ackError->SetRate(loss);

    // Assign a separate random stream to ACK packet errors
    ackError->AssignStreams(dataStreams);

    devices.Get(0)->SetAttribute(
        "ReceiveErrorModel", PointerValue(ackError));

    InternetStackHelper internet;
    internet.Install(nodes);

    TrafficControlHelper tc;
    tc.SetRootQueueDisc("ns3::FqCoDelQueueDisc");
    tc.Install(devices);

    Ipv4AddressHelper address;

    address.SetBase("10.1.1.0", "255.255.255.0");

    Ipv4InterfaceContainer interfaces = address.Assign(devices);

    ImageReceiver receiver;
    receiver.Start(nodes.Get(1), 5000);

    ImageSender sender;

    sender.Start(
        nodes.Get(0),
        interfaces.GetAddress(1),
        5000,
        image,
        payload,
        retries,
        timeoutMs);

    Simulator::Stop(Seconds(300.0));
    Simulator::Run();

    sender.CancelTimeout();

    uint64_t receivedBytes = receiver.Bytes();

    bool transferComplete =
        sender.Complete() &&
        receiver.Count() == total &&
        receivedBytes == image.size();

    bool written =
        transferComplete &&
        receiver.Write(output, total, image.size());

    bool identical =
        written &&
        SameFile(input, output);

    double duration = sender.DurationMs();

    double pdr = total
        ? 100.0 * receiver.Count() / total
        : 0.0;

    std::cout << std::fixed << std::setprecision(4);

    std::cout << "\n====================================\n";
    std::cout << "       QOS REAL JPEG TRANSFER\n";
    std::cout << "====================================\n";

    std::cout << "Scenario: " << scenario << "\n";
    std::cout << "Random seed: " << seed << "\n";
    std::cout << "Random run: " << run << "\n";
    std::cout << "Bandwidth: " << bandwidth << " Mbps\n";
    std::cout << "Link delay: " << delay << " ms\n";

    std::cout << "Input file: " << input << "\n";
    std::cout << "Output file: " << output << "\n";

    std::cout << "Actual JPEG size: "
              << image.size() << " bytes\n";

    std::cout << "Packet payload: "
              << payload << " bytes\n";

    std::cout << "Total packets: " << total << "\n";
    std::cout << "Packets transmitted: " << sender.Sent() << "\n";
    std::cout << "Packets acknowledged: " << sender.Acked() << "\n";

    std::cout << "Unique packets received: "
              << receiver.Count() << "\n";

    std::cout << "Retransmissions: " << sender.Retrans() << "\n";
    std::cout << "Packet delivery ratio: " << pdr << " %\n";

    std::cout << "Transfer completed: "
              << (transferComplete ? "YES" : "NO") << "\n";

    std::cout << "Output file written: "
              << (written ? "YES" : "NO") << "\n";

    std::cout << "Byte-for-byte identical: "
              << (identical ? "YES" : "NO") << "\n";

    std::cout << "Transfer duration: "
              << duration << " ms\n";

    if (duration > 0)
    {
        std::cout << "Approximate goodput: "
                  << (static_cast<double>(receivedBytes) * 8.0 /
                      (duration * 1000.0))
                  << " Mbps\n";
    }

    std::cout << "====================================\n";

    Simulator::Destroy();

    return identical ? 0 : 1;
}
