// qos-image-arq.cc
//
// Selective-repeat ARQ image transfer for the Smart QoS project (research plan, Section 6B).
// It extends the team's stop-and-wait program (qos-image-transfer-real.cc, kept unchanged):
//
//   * sliding window of w packets, selective acknowledgements (cumulative ack + 32-packet bitmap),
//     fast retransmit after dupThresh later packets are acknowledged, per-packet retry limit
//   * adaptive retransmission timeout (RFC 6298: SRTT + 4 * RTTVAR, never below 1.5 x SRTT; Karn's rule,
//     exponential back-off)
//   * a packet plan: variable packet lengths and a "critical" class (the JPEG header) with its own retry limit;
//     packets that exhaust their retries are skipped, so the image can be delivered partially
//   * loss models: per-packet rate (as before), per-bit rate (larger packets fail more often),
//     and a two-state Gilbert-Elliott burst model
//   * explicit queue disc (FqCoDel, CoDel, FIFO or none), UDP on-off or bulk TCP cross-traffic,
//     and a link whose rate switches between two values (unstable link)
//   * seeds and run numbers on the command line, a per-packet report (arrival and transmission times)
//   * a sweep mode that runs many transfers in one process (used to build the transfer tables)
//
// With --legacy=1 --window=1 it reproduces the team's program packet for packet (5-byte headers,
// fixed timeout, abort on the first packet that exhausts its retries).
//
// Single transfer:
//   ./ns3 run "scratch/qos-image-arq --input=img.jpg --output=rx.jpg --report=rx.csv --scenario=poor
//              --payload=1024 --window=16 --retries=3 --seed=1 --run=7"
// Sweep (one line per transfer: id,bytes,payload,window,retries,run[,plan[,report]]):
//   ./ns3 run "scratch/qos-image-arq --scenario=poor --sweep=in.csv --sweepOut=out.csv"

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/traffic-control-module.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace ns3;

// ----------------------------------------------------------------------------------------------
// Configuration
// ----------------------------------------------------------------------------------------------
struct Cfg
{
    // network
    double rateMbps = 10.0;
    double delayMs = 10.0;
    double loss = 0.001;            // packet error probability (per packet, or at refBytes for lossUnit=bit)
    std::string lossUnit = "packet"; // packet | bit
    uint32_t refBytes = 1068;       // wire size at which the per-bit model equals `loss`
    double geP = 0.0;               // Gilbert-Elliott: P(good -> bad) per packet; 0 disables the model
    double geR = 0.25;              // P(bad -> good) per packet
    double geLossBad = 0.5;
    double geLossGood = 0.0;
    std::string qdisc = "fqcodel";  // fqcodel | codel | fifo | none
    std::string cross = "none";     // none | udp | tcp
    double crossLoad = 0.0;         // mean offered load of the UDP on-off source, as a share of the link rate
    double crossOnMs = 500.0;
    double crossOffMs = 500.0;
    double unLowMbps = 0.0;         // unstable link: rate alternates between unLowMbps and unHighMbps
    double unHighMbps = 0.0;
    double unMinMs = 1000.0;
    double unMaxMs = 5000.0;
    double startS = 0.0;            // transfer start (after cross-traffic warm-up)
    double stopS = 900.0;           // hard stop of the simulation
    // transport
    uint32_t payload = 1024;
    uint32_t window = 16;
    uint32_t retries = 3;
    uint32_t critRetries = 8;
    uint32_t dupThresh = 3;
    bool legacy = false;            // 5-byte headers, plain per-packet ACK, fixed timeout, abort on failure
    double rtoInitMs = 500.0;
    double rtoMinMs = 50.0;
    double rtoMaxMs = 4000.0;
    double rtoMargin = 0.5;         // the timeout is at least (1 + rtoMargin) x SRTT
    double backoff = 2.0;
    // TCP instead of the UDP ARQ (payload is then the TCP segment size)
    std::string transport = "arq";  // arq | tcp
    std::string tcpVariant = "cubic"; // cubic | newreno | bbr | westwood | linuxreno
    double tcpMinRtoMs = 1000.0;    // RFC 6298 minimum; Linux uses 200 ms
    double tcpConnTimeoutMs = 1000.0; // initial SYN timeout (RFC 6298: 1 s)
    bool tcpWarm = false;           // true: connection already open when the image starts (persistent connection)
    double tcpWarmGapS = 5.0;       // a warm connection opens this long before the image
    uint32_t tcpBuf = 4194304;      // send and receive buffers
    uint32_t tcpDelAck = 2;         // segments per delayed ACK
    // random numbers
    uint32_t seed = 12345;
    uint64_t run = 1;
};

struct Plan
{
    std::vector<uint32_t> len;
    std::vector<uint8_t> cls;     // 0 = critical (header), 1 = data
    std::vector<uint32_t> offset; // byte offset in the file
    uint32_t bytes = 0;
};

static Plan
UniformPlan(uint32_t bytes, uint32_t payload)
{
    Plan p;
    p.bytes = bytes;
    for (uint32_t off = 0; off < bytes; off += payload)
    {
        p.len.push_back(std::min(payload, bytes - off));
        p.cls.push_back(1);
        p.offset.push_back(off);
    }
    return p;
}

static Plan
ReadPlan(const std::string& path)
{
    Plan p;
    std::ifstream in(path);
    if (!in)
    {
        NS_FATAL_ERROR("Cannot read plan " << path);
    }
    uint32_t len;
    uint32_t cls;
    uint32_t off;
    while (in >> len >> cls >> off)
    {
        p.len.push_back(len);
        p.cls.push_back(static_cast<uint8_t>(cls));
        p.offset.push_back(off);
        p.bytes = std::max(p.bytes, off + len);
    }
    return p;
}

struct Result
{
    uint32_t total = 0;
    uint32_t delivered = 0;
    bool complete = false;
    bool aborted = false;
    double senderMs = 0.0;     // start -> sender has every packet acknowledged or abandoned (the team's "duration")
    double rxCompleteMs = -1;  // start -> last missing packet arrives at the receiver; -1 if incomplete
    uint64_t wireBytes = 0;    // data packets on the wire, headers and retransmissions included
    uint64_t ackBytes = 0;
    uint32_t transmissions = 0;
    uint32_t retx = 0;
    uint32_t gaveUp = 0;
    double srttMs = 0.0;
    double rtoMs = 0.0;
    std::vector<double> arrivalMs;            // first arrival at the receiver, -1 if never
    std::vector<std::vector<double>> txMs;    // every transmission time of each packet
    std::vector<uint8_t> received;            // received file bytes (zero where missing), real-file mode only
    // TCP only: every data segment sent (ms, relative sequence, payload, wire bytes) and in-order progress
    std::vector<std::vector<double>> segTx;
    std::vector<std::pair<double, uint64_t>> rxProgress;
    double connectMs = -1.0;   // handshake time (cold) or 0 (warm)
    bool connFailed = false;
};

// ----------------------------------------------------------------------------------------------
// Gilbert-Elliott packet error model: a good and a bad state, one transition draw per packet.
// ----------------------------------------------------------------------------------------------
class GilbertElliottErrorModel : public ErrorModel
{
  public:
    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("GilbertElliottErrorModel")
                                .SetParent<ErrorModel>()
                                .SetGroupName("Network")
                                .AddConstructor<GilbertElliottErrorModel>();
        return tid;
    }

    GilbertElliottErrorModel()
    {
        m_rv = CreateObject<UniformRandomVariable>();
    }

    void Set(double p, double r, double lossGood, double lossBad)
    {
        m_p = p;
        m_r = r;
        m_lossGood = lossGood;
        m_lossBad = lossBad;
    }

    int64_t AssignStreams(int64_t stream)
    {
        m_rv->SetStream(stream);
        return 1;
    }

  private:
    bool DoCorrupt(Ptr<Packet>) override
    {
        if (m_bad)
        {
            if (m_rv->GetValue() < m_r)
            {
                m_bad = false;
            }
        }
        else if (m_rv->GetValue() < m_p)
        {
            m_bad = true;
        }
        return m_rv->GetValue() < (m_bad ? m_lossBad : m_lossGood);
    }

    void DoReset() override
    {
        m_bad = false;
    }

    Ptr<UniformRandomVariable> m_rv;
    double m_p = 0.0;
    double m_r = 1.0;
    double m_lossGood = 0.0;
    double m_lossBad = 1.0;
    bool m_bad = false;
};

NS_OBJECT_ENSURE_REGISTERED(GilbertElliottErrorModel);

// ----------------------------------------------------------------------------------------------
// Wire format
//   legacy: data = type(1) seq(4) payload;                      ack = type(1) seq(4)
//   new:    data = type(1) class(1) seq(4) interval(2) offset(4) payload
//           ack  = type(1) seq(4) cumulative(4) bitmap(4)   (bitmap bit b: packet cumulative+1+b received)
// ----------------------------------------------------------------------------------------------
static const uint8_t DATA_PACKET = 0;
static const uint8_t ACK_PACKET = 1;
static const uint32_t LEGACY_HDR = 5;
static const uint32_t DATA_HDR = 12;
static const uint32_t ACK_LEN = 13;
static const uint32_t LOWER_OVERHEAD = 30; // UDP 8 + IPv4 20 + PPP 2

static void
Put32(uint8_t* b, uint32_t v)
{
    b[0] = static_cast<uint8_t>((v >> 24) & 0xff);
    b[1] = static_cast<uint8_t>((v >> 16) & 0xff);
    b[2] = static_cast<uint8_t>((v >> 8) & 0xff);
    b[3] = static_cast<uint8_t>(v & 0xff);
}

static uint32_t
Get32(const uint8_t* b)
{
    return (static_cast<uint32_t>(b[0]) << 24) | (static_cast<uint32_t>(b[1]) << 16) |
           (static_cast<uint32_t>(b[2]) << 8) | static_cast<uint32_t>(b[3]);
}

// ----------------------------------------------------------------------------------------------
// Receiver
// ----------------------------------------------------------------------------------------------
class ArqReceiver
{
  public:
    void Start(Ptr<Node> node, uint16_t port, const Cfg& cfg, const Plan& plan, bool keepBytes, Time start)
    {
        m_cfg = &cfg;
        m_plan = &plan;
        m_start = start;
        m_got.assign(plan.len.size(), false);
        m_arrival.assign(plan.len.size(), -1.0);
        if (keepBytes)
        {
            m_bytes.assign(plan.bytes, 0);
        }
        m_keep = keepBytes;
        m_socket = Socket::CreateSocket(node, UdpSocketFactory::GetTypeId());
        m_socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), port));
        m_socket->SetRecvCallback(MakeCallback(&ArqReceiver::HandleRead, this));
    }

    uint32_t Count() const { return m_count; }
    uint64_t AckBytes() const { return m_ackBytes; }
    double LastArrivalMs() const { return m_lastNew; }
    const std::vector<double>& Arrival() const { return m_arrival; }
    std::vector<uint8_t>& Bytes() { return m_bytes; }

  private:
    void HandleRead(Ptr<Socket> socket)
    {
        Address from;
        Ptr<Packet> packet;
        const uint32_t hdr = m_cfg->legacy ? LEGACY_HDR : DATA_HDR;
        while ((packet = socket->RecvFrom(from)))
        {
            if (packet->GetSize() < hdr)
            {
                continue;
            }
            uint8_t h[DATA_HDR];
            packet->CopyData(h, hdr);
            if (h[0] != DATA_PACKET)
            {
                continue;
            }
            const uint32_t seq = m_cfg->legacy ? Get32(h + 1) : Get32(h + 2);
            if (seq >= m_got.size())
            {
                continue;
            }
            if (!m_got[seq])
            {
                m_got[seq] = true;
                ++m_count;
                m_lastNew = (Simulator::Now() - m_start).GetSeconds() * 1000.0;
                m_arrival[seq] = m_lastNew;
                if (m_keep)
                {
                    const uint32_t n = packet->GetSize() - hdr;
                    const uint32_t off = m_plan->offset[seq];
                    if (n > 0 && off + n <= m_bytes.size())
                    {
                        std::vector<uint8_t> buf(packet->GetSize());
                        packet->CopyData(buf.data(), packet->GetSize());
                        std::copy(buf.begin() + hdr, buf.end(), m_bytes.begin() + off);
                    }
                }
            }
            while (m_cum < m_got.size() && m_got[m_cum])
            {
                ++m_cum;
            }
            Ptr<Packet> ack;
            if (m_cfg->legacy)
            {
                uint8_t a[LEGACY_HDR];
                a[0] = ACK_PACKET;
                Put32(a + 1, seq);
                ack = Create<Packet>(a, LEGACY_HDR);
            }
            else
            {
                uint8_t a[ACK_LEN];
                a[0] = ACK_PACKET;
                Put32(a + 1, seq);
                Put32(a + 5, m_cum);
                uint32_t bitmap = 0;
                for (uint32_t b = 0; b < 32; ++b)
                {
                    const uint32_t s = m_cum + 1 + b;
                    if (s < m_got.size() && m_got[s])
                    {
                        bitmap |= (1u << b);
                    }
                }
                Put32(a + 9, bitmap);
                ack = Create<Packet>(a, ACK_LEN);
            }
            m_ackBytes += ack->GetSize() + LOWER_OVERHEAD;
            socket->SendTo(ack, 0, from);
        }
    }

    const Cfg* m_cfg = nullptr;
    const Plan* m_plan = nullptr;
    Ptr<Socket> m_socket;
    Time m_start;
    std::vector<bool> m_got;
    std::vector<double> m_arrival;
    std::vector<uint8_t> m_bytes;
    bool m_keep = false;
    uint32_t m_count = 0;
    uint32_t m_cum = 0;
    uint64_t m_ackBytes = 0;
    double m_lastNew = -1.0;
};

// ----------------------------------------------------------------------------------------------
// Sender
// ----------------------------------------------------------------------------------------------
class ArqSender
{
  public:
    void Start(Ptr<Node> node, Ipv4Address dest, uint16_t port, const Cfg& cfg, const Plan& plan,
               const std::vector<uint8_t>* file, Time start)
    {
        m_cfg = &cfg;
        m_plan = &plan;
        m_file = file;
        m_pk.assign(plan.len.size(), Pk());
        m_socket = Socket::CreateSocket(node, UdpSocketFactory::GetTypeId());
        m_socket->Bind();
        m_socket->Connect(InetSocketAddress(dest, port));
        m_socket->SetRecvCallback(MakeCallback(&ArqSender::HandleAck, this));
        m_start = start;
        Simulator::Schedule(start - Simulator::Now(), &ArqSender::TrySend, this);
    }

    void CancelAll()
    {
        for (auto& p : m_pk)
        {
            Simulator::Cancel(p.timer);
        }
    }

    bool Done() const { return m_done; }
    bool Aborted() const { return m_aborted; }
    double DurationMs() const
    {
        const Time end = m_done ? m_end : Simulator::Now();
        return (end - m_start).GetSeconds() * 1000.0;
    }
    uint64_t WireBytes() const { return m_wire; }
    uint32_t Transmissions() const { return m_tx; }
    uint32_t Retransmissions() const { return m_retx; }
    uint32_t GaveUp() const { return m_gaveUp; }
    double SrttMs() const { return m_srtt * 1000.0; }
    double RtoMs() const { return BaseRto().GetSeconds() * 1000.0; }
    std::vector<std::vector<double>> TxTimes() const
    {
        std::vector<std::vector<double>> out;
        out.reserve(m_pk.size());
        for (const auto& p : m_pk)
        {
            out.push_back(p.txMs);
        }
        return out;
    }

  private:
    struct Pk
    {
        uint32_t tx = 0;
        uint32_t skips = 0;
        bool acked = false;
        bool gaveUp = false;
        bool inFlight = false;
        Time lastTx;
        EventId timer;
        std::vector<double> txMs;
    };

    uint32_t MaxRetries(uint32_t i) const
    {
        return m_plan->cls[i] == 0 ? std::max(m_cfg->critRetries, m_cfg->retries) : m_cfg->retries;
    }

    Time BaseRto() const
    {
        if (m_cfg->legacy || !m_haveRtt)
        {
            return MilliSeconds(m_cfg->rtoInitMs);
        }
        // RFC 6298 with a relative floor on the variance term: once the round trip settles, RTTVAR decays
        // towards zero and SRTT + 4 * RTTVAR would fire on a few milliseconds of extra queueing.
        const double rto = m_srtt + std::max({0.001, 4.0 * m_rttvar, m_cfg->rtoMargin * m_srtt});
        return Seconds(std::min(m_cfg->rtoMaxMs / 1000.0, std::max(m_cfg->rtoMinMs / 1000.0, rto)));
    }

    Time TimerFor(const Pk& p) const
    {
        if (m_cfg->legacy)
        {
            return MilliSeconds(m_cfg->rtoInitMs);
        }
        const double t = BaseRto().GetSeconds() * std::pow(m_cfg->backoff, static_cast<double>(p.tx - 1));
        return Seconds(std::min(m_cfg->rtoMaxMs / 1000.0, t));
    }

    void TrySend()
    {
        while (!m_aborted && m_inFlight < m_cfg->window && m_next < m_pk.size())
        {
            SendPk(m_next);
            ++m_next;
        }
        CheckDone();
    }

    void SendPk(uint32_t i)
    {
        Pk& p = m_pk[i];
        const uint32_t len = m_plan->len[i];
        const uint32_t hdr = m_cfg->legacy ? LEGACY_HDR : DATA_HDR;
        std::vector<uint8_t> buf(hdr + len, 0);
        buf[0] = DATA_PACKET;
        if (m_cfg->legacy)
        {
            Put32(buf.data() + 1, i);
        }
        else
        {
            buf[1] = m_plan->cls[i];
            Put32(buf.data() + 2, i);
            buf[6] = 0;
            buf[7] = 0;
            Put32(buf.data() + 8, m_plan->offset[i]);
        }
        if (m_file && len > 0)
        {
            const uint32_t off = m_plan->offset[i];
            std::copy(m_file->begin() + off, m_file->begin() + off + len, buf.begin() + hdr);
        }
        m_socket->Send(Create<Packet>(buf.data(), buf.size()));
        ++p.tx;
        ++m_tx;
        if (p.tx > 1)
        {
            ++m_retx;
        }
        p.skips = 0;
        p.lastTx = Simulator::Now();
        p.txMs.push_back((Simulator::Now() - m_start).GetSeconds() * 1000.0);
        m_wire += buf.size() + LOWER_OVERHEAD;
        if (!p.inFlight)
        {
            p.inFlight = true;
            ++m_inFlight;
        }
        Simulator::Cancel(p.timer);
        p.timer = Simulator::Schedule(TimerFor(p), &ArqSender::OnTimeout, this, i);
    }

    void Retransmit(uint32_t i)
    {
        Pk& p = m_pk[i];
        if (p.acked || p.gaveUp)
        {
            return;
        }
        if (p.tx > MaxRetries(i))
        {
            GiveUp(i);
        }
        else
        {
            SendPk(i);
        }
    }

    void GiveUp(uint32_t i)
    {
        Pk& p = m_pk[i];
        p.gaveUp = true;
        ++m_gaveUp;
        ++m_finished;
        Simulator::Cancel(p.timer);
        if (p.inFlight)
        {
            p.inFlight = false;
            --m_inFlight;
        }
        if (m_cfg->legacy)
        {
            m_aborted = true; // the team's program stops at the first packet it cannot deliver
            CancelAll();
            m_done = true;
            m_end = Simulator::Now();
            Simulator::Stop();
        }
    }

    void OnTimeout(uint32_t i)
    {
        if (m_done)
        {
            return;
        }
        Retransmit(i);
        TrySend();
    }

    void MarkAcked(uint32_t i, bool sample)
    {
        if (i >= m_pk.size())
        {
            return;
        }
        Pk& p = m_pk[i];
        if (p.acked || p.gaveUp || p.tx == 0)
        {
            return;
        }
        p.acked = true;
        ++m_finished;
        Simulator::Cancel(p.timer);
        if (p.inFlight)
        {
            p.inFlight = false;
            --m_inFlight;
        }
        if (sample && p.tx == 1 && !m_cfg->legacy)
        {
            const double r = (Simulator::Now() - p.lastTx).GetSeconds(); // Karn: first transmissions only
            if (!m_haveRtt)
            {
                m_srtt = r;
                m_rttvar = r / 2.0;
                m_haveRtt = true;
            }
            else
            {
                m_rttvar = 0.75 * m_rttvar + 0.25 * std::fabs(m_srtt - r);
                m_srtt = 0.875 * m_srtt + 0.125 * r;
            }
        }
    }

    void HandleAck(Ptr<Socket> socket)
    {
        Address from;
        Ptr<Packet> packet;
        while ((packet = socket->RecvFrom(from)))
        {
            if (m_done)
            {
                continue;
            }
            const uint32_t need = m_cfg->legacy ? LEGACY_HDR : ACK_LEN;
            if (packet->GetSize() < need)
            {
                continue;
            }
            uint8_t a[ACK_LEN];
            packet->CopyData(a, need);
            if (a[0] != ACK_PACKET)
            {
                continue;
            }
            const uint32_t seq = Get32(a + 1);
            if (seq >= m_pk.size())
            {
                continue;
            }
            const Time ackedTx = m_pk[seq].lastTx;
            MarkAcked(seq, true);
            if (!m_cfg->legacy)
            {
                const uint32_t cum = Get32(a + 5);
                const uint32_t bitmap = Get32(a + 9);
                while (m_low < m_pk.size() && m_low < cum)
                {
                    MarkAcked(m_low, false);
                    ++m_low;
                }
                for (uint32_t b = 0; b < 32; ++b)
                {
                    if (bitmap & (1u << b))
                    {
                        MarkAcked(cum + 1 + b, false);
                    }
                }
                // Fast retransmit: an earlier packet still in flight, whose last transmission is older
                // than that of the packet just acknowledged, has been overtaken.
                if (m_cfg->dupThresh > 0)
                {
                    for (uint32_t j = m_low; j < seq && j < m_pk.size(); ++j)
                    {
                        Pk& p = m_pk[j];
                        if (!p.acked && !p.gaveUp && p.inFlight && p.lastTx < ackedTx)
                        {
                            if (++p.skips == m_cfg->dupThresh)
                            {
                                Retransmit(j);
                            }
                        }
                    }
                }
            }
            TrySend();
        }
    }

    void CheckDone()
    {
        if (!m_done && m_finished == m_pk.size())
        {
            m_done = true;
            m_end = Simulator::Now();
            Simulator::Stop();
        }
    }

    const Cfg* m_cfg = nullptr;
    const Plan* m_plan = nullptr;
    const std::vector<uint8_t>* m_file = nullptr;
    Ptr<Socket> m_socket;
    std::vector<Pk> m_pk;
    uint32_t m_next = 0;
    uint32_t m_low = 0;
    uint32_t m_inFlight = 0;
    uint32_t m_finished = 0;
    uint32_t m_gaveUp = 0;
    uint32_t m_tx = 0;
    uint32_t m_retx = 0;
    uint64_t m_wire = 0;
    bool m_done = false;
    bool m_aborted = false;
    bool m_haveRtt = false;
    double m_srtt = 0.0;
    double m_rttvar = 0.0;
    Time m_start;
    Time m_end;
};

// ----------------------------------------------------------------------------------------------
// TCP transfer of the same bytes (for the UDP-versus-TCP comparison).  Times are measured from the
// moment the application starts: the Connect() call for a new connection (handshake included), or
// the first write on a connection that is already open (warm).
// ----------------------------------------------------------------------------------------------
static const uint32_t TCP_LOWER = 22; // IPv4 20 + PPP 2 (the TCP header is counted per segment)

struct TcpClock
{
    Time start;
    bool started = false;

    double Ms() const { return started ? (Simulator::Now() - start).GetSeconds() * 1000.0 : -1.0; }
};

class TcpImageReceiver
{
  public:
    void Start(Ptr<Node> node, uint16_t port, uint32_t bytes, bool keep, TcpClock* clock)
    {
        m_total = bytes;
        m_clock = clock;
        m_keep = keep;
        if (keep)
        {
            m_bytes.reserve(bytes);
        }
        m_listen = Socket::CreateSocket(node, TcpSocketFactory::GetTypeId());
        m_listen->Bind(InetSocketAddress(Ipv4Address::GetAny(), port));
        m_listen->Listen();
        m_listen->SetAcceptCallback(MakeNullCallback<bool, Ptr<Socket>, const Address&>(),
                                    MakeCallback(&TcpImageReceiver::Accept, this));
    }

    uint64_t Got() const { return m_got; }
    bool Complete() const { return m_complete; }
    double CompleteMs() const { return m_completeMs; }
    uint64_t ControlBytes() const { return m_ctrl; }
    const std::vector<std::pair<double, uint64_t>>& Progress() const { return m_progress; }
    std::vector<uint8_t>& Bytes() { return m_bytes; }

  private:
    void Accept(Ptr<Socket> s, const Address&)
    {
        m_sock = s;
        s->SetRecvCallback(MakeCallback(&TcpImageReceiver::HandleRead, this));
        s->TraceConnectWithoutContext("Tx", MakeCallback(&TcpImageReceiver::OnTx, this));
    }

    void OnTx(Ptr<const Packet> p, const TcpHeader& h, Ptr<const TcpSocketBase>)
    {
        m_ctrl += p->GetSize() + h.GetSerializedSize() + TCP_LOWER;
    }

    void HandleRead(Ptr<Socket> s)
    {
        Ptr<Packet> p;
        while ((p = s->Recv()))
        {
            const uint32_t n = p->GetSize();
            if (n == 0)
            {
                continue;
            }
            if (m_keep)
            {
                std::vector<uint8_t> buf(n);
                p->CopyData(buf.data(), n);
                m_bytes.insert(m_bytes.end(), buf.begin(), buf.end());
            }
            m_got += n;
            m_progress.emplace_back(m_clock->Ms(), m_got);
            if (!m_complete && m_got >= m_total)
            {
                m_complete = true;
                m_completeMs = m_clock->Ms();
                Simulator::Stop();
            }
        }
    }

    Ptr<Socket> m_listen;
    Ptr<Socket> m_sock;
    TcpClock* m_clock = nullptr;
    uint32_t m_total = 0;
    uint64_t m_got = 0;
    uint64_t m_ctrl = 0;
    bool m_complete = false;
    bool m_keep = false;
    double m_completeMs = -1.0;
    std::vector<std::pair<double, uint64_t>> m_progress;
    std::vector<uint8_t> m_bytes;
};

class TcpImageSender
{
  public:
    void Start(Ptr<Node> node, Ipv4Address dest, uint16_t port, uint32_t bytes, const std::vector<uint8_t>* file,
               TcpClock* clock, Time connectAt, Time imageAt, bool warm)
    {
        m_bytes = bytes;
        m_file = file;
        m_clock = clock;
        m_imageAt = imageAt;
        m_warm = warm;
        m_dest = InetSocketAddress(dest, port);
        m_sock = Socket::CreateSocket(node, TcpSocketFactory::GetTypeId());
        m_sock->Bind();
        m_sock->SetConnectCallback(MakeCallback(&TcpImageSender::Connected, this),
                                   MakeCallback(&TcpImageSender::ConnectFailed, this));
        m_sock->TraceConnectWithoutContext("Tx", MakeCallback(&TcpImageSender::OnTx, this));
        Simulator::Schedule(connectAt - Simulator::Now(), &TcpImageSender::Connect, this);
    }

    bool Failed() const { return m_failed; }
    double ConnectMs() const { return m_connectMs; }
    uint64_t WireBytes() const { return m_wire; }
    uint64_t ControlBytes() const { return m_ctrl; }
    uint32_t Segments() const { return m_segments; }
    uint32_t Retransmissions() const { return m_retx; }
    const std::vector<std::vector<double>>& SegTx() const { return m_segTx; }

  private:
    void Connect()
    {
        m_connectCalled = Simulator::Now();
        if (!m_warm)
        {
            m_clock->start = Simulator::Now();
            m_clock->started = true;
        }
        m_sock->Connect(m_dest);
    }

    void Connected(Ptr<Socket>)
    {
        m_connectMs = m_warm ? 0.0 : (Simulator::Now() - m_connectCalled).GetSeconds() * 1000.0;
        const Time at = std::max(m_imageAt, Simulator::Now());
        Simulator::Schedule(at - Simulator::Now(), &TcpImageSender::Begin, this);
    }

    void ConnectFailed(Ptr<Socket>)
    {
        m_failed = true;
        Simulator::Stop();
    }

    void Begin()
    {
        if (m_warm)
        {
            m_clock->start = Simulator::Now();
            m_clock->started = true;
        }
        m_sock->SetSendCallback(MakeCallback(&TcpImageSender::Sendable, this));
        Fill();
    }

    void Sendable(Ptr<Socket>, uint32_t)
    {
        Fill();
    }

    void Fill()
    {
        while (m_sent < m_bytes)
        {
            const uint32_t room = m_sock->GetTxAvailable();
            if (room == 0)
            {
                return;
            }
            const uint32_t n = std::min({room, m_bytes - m_sent, 65536u});
            Ptr<Packet> p;
            if (m_file)
            {
                p = Create<Packet>(m_file->data() + m_sent, n);
            }
            else
            {
                p = Create<Packet>(n);
            }
            const int r = m_sock->Send(p);
            if (r <= 0)
            {
                return;
            }
            m_sent += static_cast<uint32_t>(r);
        }
    }

    void OnTx(Ptr<const Packet> p, const TcpHeader& h, Ptr<const TcpSocketBase>)
    {
        const uint32_t wire = p->GetSize() + h.GetSerializedSize() + TCP_LOWER;
        if (p->GetSize() == 0)
        {
            m_ctrl += wire;
            return;
        }
        const uint32_t seq = h.GetSequenceNumber().GetValue();
        if (!m_haveBase)
        {
            m_base = seq;
            m_haveBase = true;
        }
        const double rel = static_cast<double>(seq - m_base);
        if (rel < m_highest)
        {
            ++m_retx;
        }
        m_highest = std::max(m_highest, rel + p->GetSize());
        m_wire += wire;
        ++m_segments;
        m_segTx.push_back({m_clock->Ms(), rel, static_cast<double>(p->GetSize()), static_cast<double>(wire)});
    }

    Ptr<Socket> m_sock;
    InetSocketAddress m_dest = InetSocketAddress(Ipv4Address::GetAny(), 0);
    const std::vector<uint8_t>* m_file = nullptr;
    TcpClock* m_clock = nullptr;
    Time m_imageAt;
    Time m_connectCalled;
    bool m_warm = false;
    bool m_failed = false;
    bool m_haveBase = false;
    uint32_t m_base = 0;
    double m_highest = 0.0;
    double m_connectMs = -1.0;
    uint32_t m_bytes = 0;
    uint32_t m_sent = 0;
    uint64_t m_wire = 0;
    uint64_t m_ctrl = 0;
    uint32_t m_segments = 0;
    uint32_t m_retx = 0;
    std::vector<std::vector<double>> m_segTx;
};

static void
ConfigureTcp(const Cfg& cfg)
{
    std::string type = "ns3::TcpCubic";
    if (cfg.tcpVariant == "newreno")
    {
        type = "ns3::TcpNewReno";
    }
    else if (cfg.tcpVariant == "linuxreno")
    {
        type = "ns3::TcpLinuxReno";
    }
    else if (cfg.tcpVariant == "bbr")
    {
        type = "ns3::TcpBbr";
    }
    else if (cfg.tcpVariant == "westwood")
    {
        type = "ns3::TcpWestwoodPlus";
    }
    else if (cfg.tcpVariant != "cubic")
    {
        NS_FATAL_ERROR("Unknown TCP variant " << cfg.tcpVariant);
    }
    Config::SetDefault("ns3::TcpL4Protocol::SocketType", TypeIdValue(TypeId::LookupByName(type)));
    Config::SetDefault("ns3::TcpSocket::SegmentSize", UintegerValue(cfg.payload));
    Config::SetDefault("ns3::TcpSocket::SndBufSize", UintegerValue(cfg.tcpBuf));
    Config::SetDefault("ns3::TcpSocket::RcvBufSize", UintegerValue(cfg.tcpBuf));
    Config::SetDefault("ns3::TcpSocket::ConnTimeout", TimeValue(MilliSeconds(cfg.tcpConnTimeoutMs)));
    Config::SetDefault("ns3::TcpSocket::DelAckCount", UintegerValue(cfg.tcpDelAck));
    Config::SetDefault("ns3::TcpSocketBase::MinRto", TimeValue(MilliSeconds(cfg.tcpMinRtoMs)));
    Config::SetDefault("ns3::TcpSocketState::EnablePacing", BooleanValue(cfg.tcpVariant == "bbr"));
}

// ----------------------------------------------------------------------------------------------
// Unstable link: both devices switch between two data rates after random dwell times.
// ----------------------------------------------------------------------------------------------
static void
SwitchRate(NetDeviceContainer devices, Ptr<UniformRandomVariable> rv, const Cfg* cfg, bool high)
{
    const double mbps = high ? cfg->unHighMbps : cfg->unLowMbps;
    for (uint32_t i = 0; i < devices.GetN(); ++i)
    {
        devices.Get(i)->SetAttribute("DataRate", DataRateValue(DataRate(static_cast<uint64_t>(mbps * 1e6))));
    }
    const double dwell = rv->GetValue(cfg->unMinMs, cfg->unMaxMs);
    Simulator::Schedule(MilliSeconds(dwell), &SwitchRate, devices, rv, cfg, !high);
}

// ----------------------------------------------------------------------------------------------
// One transfer
// ----------------------------------------------------------------------------------------------
static Result
RunOnce(const Cfg& cfg, const Plan& plan, const std::vector<uint8_t>* file)
{
    RngSeedManager::SetSeed(cfg.seed);
    RngSeedManager::SetRun(cfg.run);
    const bool tcp = cfg.transport == "tcp";
    if (tcp)
    {
        ConfigureTcp(cfg);
    }
    else if (cfg.transport != "arq")
    {
        NS_FATAL_ERROR("Unknown transport " << cfg.transport);
    }

    NodeContainer nodes;
    nodes.Create(2);

    PointToPointHelper p2p;
    p2p.SetQueue("ns3::DropTailQueue", "MaxSize", StringValue("100p"));
    p2p.SetDeviceAttribute("DataRate", DataRateValue(DataRate(std::to_string(cfg.rateMbps) + "Mbps")));
    p2p.SetChannelAttribute("Delay", TimeValue(MilliSeconds(cfg.delayMs)));
    NetDeviceContainer devices = p2p.Install(nodes);

    // Error models on both receive sides: data (stream 0) and acknowledgements (stream 1), as in the
    // team's program.
    if (cfg.geP > 0.0)
    {
        Ptr<GilbertElliottErrorModel> d = CreateObject<GilbertElliottErrorModel>();
        d->Set(cfg.geP, cfg.geR, cfg.geLossGood, cfg.geLossBad);
        d->AssignStreams(0);
        devices.Get(1)->SetAttribute("ReceiveErrorModel", PointerValue(d));
        Ptr<GilbertElliottErrorModel> a = CreateObject<GilbertElliottErrorModel>();
        a->Set(cfg.geP, cfg.geR, cfg.geLossGood, cfg.geLossBad);
        a->AssignStreams(1);
        devices.Get(0)->SetAttribute("ReceiveErrorModel", PointerValue(a));
    }
    else
    {
        const bool bit = cfg.lossUnit == "bit";
        const double rate =
            bit ? 1.0 - std::pow(1.0 - cfg.loss, 1.0 / (8.0 * cfg.refBytes)) : cfg.loss;
        Ptr<RateErrorModel> d = CreateObject<RateErrorModel>();
        d->SetUnit(bit ? RateErrorModel::ERROR_UNIT_BIT : RateErrorModel::ERROR_UNIT_PACKET);
        d->SetRate(rate);
        const int64_t used = d->AssignStreams(0);
        devices.Get(1)->SetAttribute("ReceiveErrorModel", PointerValue(d));
        Ptr<RateErrorModel> a = CreateObject<RateErrorModel>();
        a->SetUnit(bit ? RateErrorModel::ERROR_UNIT_BIT : RateErrorModel::ERROR_UNIT_PACKET);
        a->SetRate(rate);
        a->AssignStreams(used);
        devices.Get(0)->SetAttribute("ReceiveErrorModel", PointerValue(a));
    }

    InternetStackHelper internet;
    internet.Install(nodes);

    TrafficControlHelper tc;
    if (cfg.qdisc == "fqcodel")
    {
        tc.SetRootQueueDisc("ns3::FqCoDelQueueDisc");
        tc.Install(devices);
    }
    else if (cfg.qdisc == "codel")
    {
        tc.SetRootQueueDisc("ns3::CoDelQueueDisc");
        tc.Install(devices);
    }
    else if (cfg.qdisc == "fifo")
    {
        tc.SetRootQueueDisc("ns3::FifoQueueDisc", "MaxSize", StringValue("1000p"));
        tc.Install(devices);
    }
    else if (cfg.qdisc != "none")
    {
        NS_FATAL_ERROR("Unknown queue disc " << cfg.qdisc);
    }

    Ipv4AddressHelper address;
    address.SetBase("10.1.1.0", "255.255.255.0");
    Ipv4InterfaceContainer interfaces = address.Assign(devices);
    if (cfg.qdisc == "none")
    {
        tc.Uninstall(devices); // Assign() installs the default FqCoDel; remove it for a DropTail-only link
    }

    const Time start = Seconds(cfg.startS);

    ArqReceiver receiver;
    ArqSender sender;
    TcpClock clock;
    TcpImageReceiver tcpRx;
    TcpImageSender tcpTx;
    if (tcp)
    {
        const Time imageAt = cfg.tcpWarm ? start + Seconds(cfg.tcpWarmGapS) : start;
        tcpRx.Start(nodes.Get(1), 5000, plan.bytes, file != nullptr, &clock);
        tcpTx.Start(nodes.Get(0), interfaces.GetAddress(1), 5000, plan.bytes, file, &clock, start, imageAt,
                    cfg.tcpWarm);
    }
    else
    {
        receiver.Start(nodes.Get(1), 5000, cfg, plan, file != nullptr, start);
        sender.Start(nodes.Get(0), interfaces.GetAddress(1), 5000, cfg, plan, file, start);
    }

    // Cross-traffic from the sender's node to the receiver's node, sharing the bottleneck queue.
    ApplicationContainer crossApps;
    if (cfg.cross == "udp" && cfg.crossLoad > 0.0)
    {
        const double duty = cfg.crossOnMs / (cfg.crossOnMs + cfg.crossOffMs);
        const double peak = cfg.crossLoad * cfg.rateMbps * 1e6 / duty;
        OnOffHelper onoff("ns3::UdpSocketFactory", InetSocketAddress(interfaces.GetAddress(1), 6000));
        onoff.SetAttribute("DataRate", DataRateValue(DataRate(static_cast<uint64_t>(peak))));
        onoff.SetAttribute("PacketSize", UintegerValue(1000));
        onoff.SetAttribute("OnTime",
                           StringValue("ns3::ExponentialRandomVariable[Mean=" +
                                       std::to_string(cfg.crossOnMs / 1000.0) + "]"));
        onoff.SetAttribute("OffTime",
                           StringValue("ns3::ExponentialRandomVariable[Mean=" +
                                       std::to_string(cfg.crossOffMs / 1000.0) + "]"));
        crossApps = onoff.Install(nodes.Get(0));
        onoff.AssignStreams(NodeContainer(nodes.Get(0)), 200);
        PacketSinkHelper sink("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), 6000));
        crossApps.Add(sink.Install(nodes.Get(1)));
    }
    else if (cfg.cross == "tcp")
    {
        BulkSendHelper bulk("ns3::TcpSocketFactory", InetSocketAddress(interfaces.GetAddress(1), 6000));
        bulk.SetAttribute("MaxBytes", UintegerValue(0));
        crossApps = bulk.Install(nodes.Get(0));
        PacketSinkHelper sink("ns3::TcpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), 6000));
        crossApps.Add(sink.Install(nodes.Get(1)));
    }
    if (crossApps.GetN() > 0)
    {
        crossApps.Start(Seconds(0.0));
    }

    Ptr<UniformRandomVariable> rateRv;
    if (cfg.unLowMbps > 0.0 && cfg.unHighMbps > 0.0)
    {
        rateRv = CreateObject<UniformRandomVariable>();
        rateRv->SetStream(300);
        const bool high = rateRv->GetValue() < 0.5;
        Simulator::ScheduleNow(&SwitchRate, devices, rateRv, &cfg, high);
    }

    Simulator::Stop(Seconds(cfg.stopS));
    Simulator::Run();
    sender.CancelAll();

    if (tcp)
    {
        Result r;
        const uint32_t mss = std::max(1u, cfg.payload);
        r.total = (plan.bytes + mss - 1) / mss;
        r.complete = tcpRx.Complete();
        r.delivered = r.complete ? r.total : static_cast<uint32_t>(tcpRx.Got() / mss);
        r.connFailed = tcpTx.Failed();
        r.aborted = r.connFailed;
        r.rxCompleteMs = r.complete ? tcpRx.CompleteMs() : -1.0;
        r.senderMs = r.complete ? tcpRx.CompleteMs() : std::max(0.0, clock.Ms());
        r.wireBytes = tcpTx.WireBytes();
        r.ackBytes = tcpRx.ControlBytes() + tcpTx.ControlBytes();
        r.transmissions = tcpTx.Segments();
        r.retx = tcpTx.Retransmissions();
        r.gaveUp = r.complete ? 0 : 1;
        r.connectMs = tcpTx.ConnectMs();
        r.segTx = tcpTx.SegTx();
        r.rxProgress = tcpRx.Progress();
        if (file)
        {
            r.received = tcpRx.Bytes();
            r.received.resize(plan.bytes, 0);
        }
        Simulator::Destroy();
        return r;
    }

    Result r;
    r.total = static_cast<uint32_t>(plan.len.size());
    r.delivered = receiver.Count();
    r.complete = r.delivered == r.total;
    r.aborted = sender.Aborted();
    r.senderMs = sender.DurationMs();
    r.rxCompleteMs = r.complete ? receiver.LastArrivalMs() : -1.0;
    r.wireBytes = sender.WireBytes();
    r.ackBytes = receiver.AckBytes();
    r.transmissions = sender.Transmissions();
    r.retx = sender.Retransmissions();
    r.gaveUp = sender.GaveUp();
    r.srttMs = sender.SrttMs();
    r.rtoMs = sender.RtoMs();
    r.arrivalMs = receiver.Arrival();
    r.txMs = sender.TxTimes();
    if (file)
    {
        r.received = receiver.Bytes();
    }
    Simulator::Destroy();
    return r;
}

static void
WriteTcpReport(const std::string& path, const Result& r)
{
    std::ofstream out(path);
    out << std::fixed << std::setprecision(4);
    out << "# tcp report: C connect_ms failed | T tx_ms rel_seq payload wire | R rx_ms inorder_bytes\n";
    out << "C " << r.connectMs << " " << (r.connFailed ? 1 : 0) << "\n";
    for (const auto& s : r.segTx)
    {
        out << "T " << s[0] << " " << static_cast<uint64_t>(s[1]) << " " << static_cast<uint32_t>(s[2]) << " "
            << static_cast<uint32_t>(s[3]) << "\n";
    }
    for (const auto& p : r.rxProgress)
    {
        out << "R " << p.first << " " << p.second << "\n";
    }
}

static void
WriteReport(const std::string& path, const Plan& plan, const Result& r, bool tcp = false)
{
    if (tcp)
    {
        WriteTcpReport(path, r);
        return;
    }
    std::ofstream out(path);
    out << std::fixed << std::setprecision(4);
    out << "# seq class length offset arrival_ms transmissions tx_ms\n";
    for (uint32_t i = 0; i < r.total; ++i)
    {
        out << i << " " << static_cast<uint32_t>(plan.cls[i]) << " " << plan.len[i] << " " << plan.offset[i] << " "
            << r.arrivalMs[i] << " " << r.txMs[i].size() << " ";
        for (size_t k = 0; k < r.txMs[i].size(); ++k)
        {
            out << (k ? ";" : "") << r.txMs[i][k];
        }
        if (r.txMs[i].empty())
        {
            out << "-";
        }
        out << "\n";
    }
}

static std::vector<uint8_t>
ReadFile(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

static std::vector<std::string>
Split(const std::string& s, char sep)
{
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep))
    {
        out.push_back(item);
    }
    return out;
}

int
main(int argc, char* argv[])
{
    Cfg cfg;
    std::string scenario;
    std::string input;
    std::string output;
    std::string report;
    std::string planPath;
    std::string sweep;
    std::string sweepOut = "sweep_out.csv";
    uint32_t bytes = 0;

    CommandLine cmd(__FILE__);
    cmd.AddValue("scenario", "preset: good, moderate or poor (sets rate, delay and loss)", scenario);
    cmd.AddValue("rateMbps", "link rate", cfg.rateMbps);
    cmd.AddValue("delayMs", "one-way link delay", cfg.delayMs);
    cmd.AddValue("loss", "packet error probability", cfg.loss);
    cmd.AddValue("lossUnit", "packet or bit", cfg.lossUnit);
    cmd.AddValue("refBytes", "wire size at which the per-bit model equals --loss", cfg.refBytes);
    cmd.AddValue("geP", "Gilbert-Elliott P(good->bad) per packet (0 = off)", cfg.geP);
    cmd.AddValue("geR", "Gilbert-Elliott P(bad->good) per packet", cfg.geR);
    cmd.AddValue("geLossBad", "loss probability in the bad state", cfg.geLossBad);
    cmd.AddValue("geLossGood", "loss probability in the good state", cfg.geLossGood);
    cmd.AddValue("qdisc", "fqcodel, codel, fifo or none", cfg.qdisc);
    cmd.AddValue("cross", "cross-traffic: none, udp or tcp", cfg.cross);
    cmd.AddValue("crossLoad", "mean UDP cross-traffic load as a share of the link rate", cfg.crossLoad);
    cmd.AddValue("crossOnMs", "mean on period of the UDP source", cfg.crossOnMs);
    cmd.AddValue("crossOffMs", "mean off period of the UDP source", cfg.crossOffMs);
    cmd.AddValue("unLowMbps", "unstable link: low rate (0 = stable link)", cfg.unLowMbps);
    cmd.AddValue("unHighMbps", "unstable link: high rate", cfg.unHighMbps);
    cmd.AddValue("unMinMs", "unstable link: shortest dwell time", cfg.unMinMs);
    cmd.AddValue("unMaxMs", "unstable link: longest dwell time", cfg.unMaxMs);
    cmd.AddValue("startS", "transfer start time (warm-up for cross-traffic)", cfg.startS);
    cmd.AddValue("stopS", "hard stop of the simulation", cfg.stopS);
    cmd.AddValue("payload", "payload bytes per packet when no plan is given", cfg.payload);
    cmd.AddValue("window", "packets in flight", cfg.window);
    cmd.AddValue("retries", "retransmissions per data packet", cfg.retries);
    cmd.AddValue("critRetries", "retransmissions per critical (header) packet", cfg.critRetries);
    cmd.AddValue("dupThresh", "later acknowledgements that trigger a fast retransmit (0 = off)", cfg.dupThresh);
    cmd.AddValue("legacy", "reproduce the team's stop-and-wait wire format and timer", cfg.legacy);
    cmd.AddValue("rtoInitMs", "initial (or, with --legacy, fixed) retransmission timeout", cfg.rtoInitMs);
    cmd.AddValue("timeoutMs", "alias of --rtoInitMs", cfg.rtoInitMs);
    cmd.AddValue("rtoMinMs", "lower bound of the adaptive timeout", cfg.rtoMinMs);
    cmd.AddValue("rtoMaxMs", "upper bound of the adaptive timeout", cfg.rtoMaxMs);
    cmd.AddValue("rtoMargin", "the adaptive timeout is at least (1 + rtoMargin) x SRTT", cfg.rtoMargin);
    cmd.AddValue("backoff", "timeout multiplier per retransmission", cfg.backoff);
    cmd.AddValue("transport", "arq (UDP selective repeat, default) or tcp", cfg.transport);
    cmd.AddValue("tcpVariant", "cubic, newreno, linuxreno, bbr or westwood", cfg.tcpVariant);
    cmd.AddValue("tcpMinRtoMs", "TCP minimum retransmission timeout (RFC 6298: 1000, Linux: 200)", cfg.tcpMinRtoMs);
    cmd.AddValue("tcpConnTimeoutMs", "TCP SYN retransmission timeout", cfg.tcpConnTimeoutMs);
    cmd.AddValue("tcpWarm", "connection already open when the image starts", cfg.tcpWarm);
    cmd.AddValue("tcpWarmGapS", "a warm connection opens this many seconds before the image", cfg.tcpWarmGapS);
    cmd.AddValue("tcpBuf", "TCP send and receive buffer bytes", cfg.tcpBuf);
    cmd.AddValue("tcpDelAck", "segments per delayed ACK", cfg.tcpDelAck);
    cmd.AddValue("seed", "random seed", cfg.seed);
    cmd.AddValue("run", "random run number", cfg.run);
    cmd.AddValue("input", "file to send (real bytes)", input);
    cmd.AddValue("bytes", "send this many dummy bytes instead of a file", bytes);
    cmd.AddValue("output", "where to write the received bytes (zeros where packets are missing)", output);
    cmd.AddValue("report", "per-packet report (arrival and transmission times)", report);
    cmd.AddValue("plan", "packet plan: one 'length class offset' line per packet, in sending order", planPath);
    cmd.AddValue("sweep", "CSV of transfers: id,bytes,payload,window,retries,run[,plan[,report]]", sweep);
    cmd.AddValue("sweepOut", "CSV of sweep results", sweepOut);
    cmd.Parse(argc, argv);

    if (scenario == "good")
    {
        cfg.rateMbps = 10.0, cfg.delayMs = 10.0, cfg.loss = 0.001;
    }
    else if (scenario == "moderate")
    {
        cfg.rateMbps = 2.0, cfg.delayMs = 50.0, cfg.loss = 0.02;
    }
    else if (scenario == "poor")
    {
        cfg.rateMbps = 0.5, cfg.delayMs = 100.0, cfg.loss = 0.05;
    }
    else if (!scenario.empty())
    {
        NS_FATAL_ERROR("Invalid scenario");
    }
    if (cfg.legacy)
    {
        cfg.dupThresh = 0;
    }

    // ---------------------------------------------------------------- sweep mode
    if (!sweep.empty())
    {
        std::ifstream in(sweep);
        if (!in)
        {
            NS_FATAL_ERROR("Cannot read " << sweep);
        }
        std::ofstream out(sweepOut);
        out << std::fixed << std::setprecision(3);
        out << "id,bytes,payload,window,retries,run,total,delivered,complete,rx_complete_ms,sender_ms,"
               "wire_bytes,ack_bytes,transmissions,gave_up\n";
        std::string line;
        while (std::getline(in, line))
        {
            if (line.empty() || line[0] == '#')
            {
                continue;
            }
            const std::vector<std::string> f = Split(line, ',');
            if (f.size() < 6)
            {
                NS_FATAL_ERROR("Bad sweep line: " << line);
            }
            Cfg c = cfg;
            const uint32_t nbytes = static_cast<uint32_t>(std::stoul(f[1]));
            c.payload = static_cast<uint32_t>(std::stoul(f[2]));
            c.window = static_cast<uint32_t>(std::stoul(f[3]));
            c.retries = static_cast<uint32_t>(std::stoul(f[4]));
            c.run = std::stoull(f[5]);
            const bool hasPlan = f.size() > 6 && f[6] != "-" && !f[6].empty();
            const Plan plan = hasPlan ? ReadPlan(f[6]) : UniformPlan(nbytes, c.payload);
            const Result r = RunOnce(c, plan, nullptr);
            if (f.size() > 7 && f[7] != "-" && !f[7].empty())
            {
                WriteReport(f[7], plan, r, c.transport == "tcp");
            }
            out << f[0] << "," << plan.bytes << "," << c.payload << "," << c.window << "," << c.retries << ","
                << c.run << "," << r.total << "," << r.delivered << "," << (r.complete ? 1 : 0) << ","
                << r.rxCompleteMs << "," << r.senderMs << "," << r.wireBytes << "," << r.ackBytes << ","
                << r.transmissions << "," << r.gaveUp << "\n";
        }
        return 0;
    }

    // ---------------------------------------------------------------- single transfer
    std::vector<uint8_t> file;
    if (!input.empty())
    {
        file = ReadFile(input);
        if (file.empty())
        {
            NS_FATAL_ERROR("Input file is empty or missing");
        }
        bytes = static_cast<uint32_t>(file.size());
    }
    if (bytes == 0 && planPath.empty())
    {
        NS_FATAL_ERROR("Specify --input, --bytes or --plan");
    }
    const Plan plan = planPath.empty() ? UniformPlan(bytes, cfg.payload) : ReadPlan(planPath);
    if (!file.empty() && plan.bytes > file.size())
    {
        NS_FATAL_ERROR("Plan is longer than the input file");
    }

    const Result r = RunOnce(cfg, plan, file.empty() ? nullptr : &file);

    bool identical = false;
    if (!file.empty())
    {
        identical = r.complete && r.received.size() == file.size() &&
                    std::equal(file.begin(), file.end(), r.received.begin());
        if (!output.empty())
        {
            std::ofstream out(output, std::ios::binary);
            out.write(reinterpret_cast<const char*>(r.received.data()),
                      static_cast<std::streamsize>(r.received.size()));
        }
    }
    if (!report.empty())
    {
        WriteReport(report, plan, r, cfg.transport == "tcp");
    }

    const double goodput =
        r.complete && r.senderMs > 0 ? plan.bytes * 8.0 / (r.senderMs / 1000.0) / 1e6 : 0.0;
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "\n====================================\n";
    std::cout << "   QOS IMAGE TRANSFER, SELECTIVE REPEAT\n";
    std::cout << "====================================\n";
    std::cout << "Link: " << cfg.rateMbps << " Mbps, " << cfg.delayMs << " ms, loss " << cfg.loss << " per "
              << cfg.lossUnit << ", queue disc " << cfg.qdisc << "\n";
    std::cout << "Random seed: " << cfg.seed << "\n";
    std::cout << "Random run: " << cfg.run << "\n";
    std::cout << "Transport: " << cfg.transport
              << (cfg.transport == "tcp" ? " " + cfg.tcpVariant + (cfg.tcpWarm ? " warm" : " new connection") : "")
              << "\n";
    if (cfg.transport == "tcp")
    {
        std::cout << "Handshake: " << r.connectMs << " ms\n";
    }
    std::cout << "Window: " << cfg.window << "\n";
    std::cout << "Retries: " << cfg.retries << "\n";
    std::cout << "File bytes: " << plan.bytes << "\n";
    std::cout << "Total packets: " << r.total << "\n";
    std::cout << "Packets transmitted: " << r.transmissions << "\n";
    std::cout << "Unique packets received: " << r.delivered << "\n";
    std::cout << "Retransmissions: " << r.retx << "\n";
    std::cout << "Packets abandoned: " << r.gaveUp << "\n";
    std::cout << "Transfer completed: " << (r.complete ? "YES" : "NO") << "\n";
    std::cout << "Byte-for-byte identical: " << (identical ? "YES" : "NO") << "\n";
    std::cout << "Transfer duration: " << r.senderMs << " ms\n";
    std::cout << "Receiver complete: " << r.rxCompleteMs << " ms\n";
    std::cout << "Wire bytes: " << r.wireBytes << "\n";
    std::cout << "Ack bytes: " << r.ackBytes << "\n";
    std::cout << "Smoothed RTT: " << r.srttMs << " ms\n";
    std::cout << "Timeout: " << r.rtoMs << " ms\n";
    std::cout << "Approximate goodput: " << goodput << " Mbps\n";
    std::cout << "====================================\n";
    return 0;
}
