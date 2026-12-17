/*
 * simulation_la50.cc —
 *
 * ═══════════════════════════════════════════════════════════════════════
 * DANH SÁCH
 * ═══════════════════════════════════════════════════════════════════════
 * 1) TOPOLOGY 
 *      - Nốt 0–9   (N1–N10, 1-based) → nốt 10 (N11), access 20Mbps/5ms
 *      - Nốt 10–11 (N11–N12)          bottleneck 10Mbps/50ms
 *      - Nốt 12–49 (N13–N50)          → nốt 11 (N12), access 20Mbps/5ms
 *
 * 2) TRAFFIC 
 *      - TCP send : nốt 0–5   (N1–N6)   → TCP receive: nốt 12–17  (N13–N18)
 *      - UDP send : nốt 6–9   (N7–N10)  → UDP receive: nốt 46–49  (N47–N50)
 *    Vì bên gửi luôn ở phía N11 và bên nhận luôn ở phía N12, MỌI gói tin
 *    (cả TCP lẫn UDP) đều BẮT BUỘC phải đi qua link bottleneck (10↔11).
 *
 * 3) HÀNG ĐỢI BOTTLENECK = 300 GÓI ( "rớt gói khi hàng đợi
 *    (300 gói) đầy") — mặc định NS-3 (thường100p), set tường minh 300p qua bottleneck.SetQueue(...).
 *
 * ═══════════════════════════════════════════════════════════════════════
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/applications-module.h"
#include "ns3/netanim-module.h"
#include "ns3/traffic-control-module.h"
#include "ns3/ipv4-queue-disc-item.h"
#include "ns3/tcp-header.h"
#include "ns3/udp-header.h"
#include "ns3/ppp-header.h"

#include <fstream>
#include <sstream>
#include <string>
#include <map>
#include <tuple>
#include <memory>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("SimulationLA50v2");

// ================= CSV (DUY NHẤT — hợp nhất IP header + queue + RTT) =================
std::ofstream csv;

// RTT toàn cục gần nhất quan sát được từ tầng TCP 
double g_lastRttMs = 0.0;

// Khóa định danh 1 gói tin xuyên suốt các hop: (src_ip, dst_ip, identification)
using PacketKey = std::tuple<uint32_t, uint32_t, uint16_t>;

static PacketKey MakeKey(const Ipv4Header &ipHeader)
{
    return std::make_tuple(ipHeader.GetSource().Get(),
                            ipHeader.GetDestination().Get(),
                            ipHeader.GetIdentification());
}

// ================= TRACE IP HEADER =================

void TraceIpHeaderCommon(const std::string &eventType,
                          Ptr<const Packet> packet)
{
    Ptr<Packet> copy = packet->Copy();
    Ipv4Header ipHeader;

    if (copy->PeekHeader(ipHeader))
    {
        bool DF = ipHeader.IsDontFragment();
        bool MF = !ipHeader.IsLastFragment();

        int ackFlag = -1;         // -1 = không áp dụng (không phải TCP)
        int64_t seqNum = -1;      // -1 = không áp dụng (không phải TCP)
        int32_t srcPort = -1;     // -1 = không xác định được (không phải TCP/UDP)
        int32_t dstPort = -1;

        if ((uint32_t)ipHeader.GetProtocol() == 6)   // 6 = TCP
        {
            Ptr<Packet> afterIp = copy->Copy();
            afterIp->RemoveHeader(ipHeader);
            TcpHeader tcpHeader;
            if (afterIp->PeekHeader(tcpHeader))
            {
                ackFlag = (tcpHeader.GetFlags() & TcpHeader::ACK) ? 1 : 0;
                seqNum = static_cast<int64_t>(tcpHeader.GetSequenceNumber().GetValue());
                srcPort = tcpHeader.GetSourcePort();
                dstPort = tcpHeader.GetDestinationPort();
            }
        }
        else if ((uint32_t)ipHeader.GetProtocol() == 17)   // 17 = UDP
        {
            Ptr<Packet> afterIp = copy->Copy();
            afterIp->RemoveHeader(ipHeader);
            UdpHeader udpHeader;
            if (afterIp->PeekHeader(udpHeader))
            {
                srcPort = udpHeader.GetSourcePort();
                dstPort = udpHeader.GetDestinationPort();
            }
        }

        csv
            << Simulator::Now().GetSeconds() << ","
            << eventType << ","
            << ","                                   // direction (chỉ áp dụng cho ENQUEUE/DEQUEUE/DROP)
            << ipHeader.GetSource() << ","
            << ipHeader.GetDestination() << ","
            << (uint32_t)ipHeader.GetProtocol() << ","
            << (uint32_t)ipHeader.GetTos() << ","
            << (uint32_t)ipHeader.GetTtl() << ","
            << (uint32_t)ipHeader.GetIdentification() << ","
            << ipHeader.GetFragmentOffset() << ","
            << MF << ","
            << DF << ","
            << ipHeader.GetPayloadSize() << ","
            << ackFlag << ","
            << seqNum << ","                          // số thứ tự TCP (rỗng/-1 nếu UDP)
            << srcPort << ","                          // MỚI (v7): cổng nguồn (-1 nếu không phải TCP/UDP)
            << dstPort << ","                          // MỚI (v7): cổng đích
            << "," << ","                            // queue_size, d_queue_ms (không áp dụng)
            << "," << g_lastRttMs                     // rtt_context (bỏ trống), rtt_ms (snapshot gần nhất)
            << std::endl;
    }
}

// Wrapper khớp đúng chữ ký (signature) của trace source Ipv4L3Protocol/Tx
void TraceIpHeaderTx(std::string context,
                      Ptr<const Packet> packet,
                      Ptr<Ipv4> ipv4,
                      uint32_t interface)
{
    TraceIpHeaderCommon("TX", packet);
}

// Wrapper khớp đúng chữ ký của trace source Ipv4L3Protocol/Rx
// (Rx trace nguồn có thêm interface đến — cùng kiểu tham số nên dùng chung được)
void TraceIpHeaderRx(std::string context,
                      Ptr<const Packet> packet,
                      Ptr<Ipv4> ipv4,
                      uint32_t interface)
{
    TraceIpHeaderCommon("RX", packet);
}

// ================= TRACE HÀNG ĐỢI TẠI BOTTLENECK =================
// Ghi lại ENQUEUE / DEQUEUE / DROP thật của hàng đợi bottleneck (cả 2 chiều),
// hoạt động với CẢ DropTailQueue<Packet> (chế độ droptail) LẪN QueueDisc
// (chế độ codel/fqcodel/pie/cake), cho ra queue_size và d_queue THẬT thay vì NaN.

std::map<PacketKey, double> g_enqueueTime;   // key -> thời điểm vào hàng đợi (s)
uint32_t g_queueOcc[2] = {0, 0};             // occupancy hiện tại: [0]=N11->N12, [1]=N12->N11

static void WriteQueueRow(int dir, const std::string &evt, const Ipv4Header &ipHeader, double dQueueMs)
{
    csv
        << Simulator::Now().GetSeconds() << ","
        << evt << ","
        << dir << ","
        << ipHeader.GetSource() << ","
        << ipHeader.GetDestination() << ","
        << "," << "," << ","                      // protocol, tos, ttl (không áp dụng)
        << (uint32_t)ipHeader.GetIdentification() << ","
        << "," << "," << ","                       // fragment_offset, MF, DF (de trong)
        << ipHeader.GetPayloadSize() << ","        // v6: payload_size GHI TRUC TIEP tai ENQUEUE/DEQUEUE/DROP
                                                    // (cung dinh nghia voi dong TX) - khong can ghep TX
                                                    // gan nhat nua (ghep sai khi AQM xep lai thu tu goi: FQ-CoDel, CAKE)
        << "," << ","                               // tcp_ack_flag, tcp_seq
        << "," << ","                               // MỚI (v7): src_port, dst_port
        << g_queueOcc[dir] << ","
        << dQueueMs << ","
        << "," << g_lastRttMs                       // rtt_context (bỏ trống), rtt_ms (snapshot)
        << std::endl;
}

// Đọc IPv4 header từ gói tin nằm TRONG hàng đợi thiết bị (device Queue<Packet>).
static bool TryPeekIpv4Header(Ptr<const Packet> packet, Ipv4Header &ipHeader)
{
    Ptr<Packet> copy = packet->Copy();
    if (copy->PeekHeader(ipHeader))
    {
        return true;
    }
    copy = packet->Copy();
    PppHeader ppp;
    copy->RemoveHeader(ppp);
    return copy->PeekHeader(ipHeader);
}

void QueueEnqueueHandler(int dir, Ptr<const Packet> packet)
{
    g_queueOcc[dir]++;
    Ipv4Header ipHeader;
    if (TryPeekIpv4Header(packet, ipHeader))
    {
        g_enqueueTime[MakeKey(ipHeader)] = Simulator::Now().GetSeconds();
        WriteQueueRow(dir, "ENQUEUE", ipHeader, 0.0);
    }
}

void QueueDequeueHandler(int dir, Ptr<const Packet> packet)
{
    if (g_queueOcc[dir] > 0) g_queueOcc[dir]--;
    Ipv4Header ipHeader;
    if (TryPeekIpv4Header(packet, ipHeader))
    {
        double dQueueMs = 0.0;
        auto it = g_enqueueTime.find(MakeKey(ipHeader));
        if (it != g_enqueueTime.end())
        {
            dQueueMs = (Simulator::Now().GetSeconds() - it->second) * 1000.0;
            g_enqueueTime.erase(it);
        }
        WriteQueueRow(dir, "DEQUEUE", ipHeader, dQueueMs);
    }
}

void QueueDropHandler(int dir, Ptr<const Packet> packet)
{
    // Gói bị rớt không rời hàng đợi qua Dequeue nên phải tự trừ occupancy ở đây
    if (g_queueOcc[dir] > 0) g_queueOcc[dir]--;
    Ipv4Header ipHeader;
    if (TryPeekIpv4Header(packet, ipHeader))
    {
        g_enqueueTime.erase(MakeKey(ipHeader));
        WriteQueueRow(dir, "DROP", ipHeader, 0.0);
    }
}

// ---- Wrapper cho QueueDisc (che do AQM: codel/fqcodel/pie/cake/red/ared) ----
// QueueDisc dung Ptr<const QueueDiscItem> thay vi Ptr<const Packet>.

static bool TryGetIpv4HeaderFromQueueDiscItem(Ptr<const QueueDiscItem> item, Ipv4Header &ipHeader)
{
    Ptr<const Ipv4QueueDiscItem> ipItem = DynamicCast<const Ipv4QueueDiscItem>(item);
    if (ipItem)
    {
        ipHeader = ipItem->GetHeader();
        return true;
    }
    return false;
}

void QueueDiscEnqueueHandler(int dir, Ptr<const QueueDiscItem> item)
{
    g_queueOcc[dir]++;
    Ipv4Header ipHeader;
    if (TryGetIpv4HeaderFromQueueDiscItem(item, ipHeader))
    {
        g_enqueueTime[MakeKey(ipHeader)] = Simulator::Now().GetSeconds();
        WriteQueueRow(dir, "ENQUEUE", ipHeader, 0.0);
    }
}
void QueueDiscDequeueHandler(int dir, Ptr<const QueueDiscItem> item)
{
    if (g_queueOcc[dir] > 0) g_queueOcc[dir]--;
    Ipv4Header ipHeader;
    if (TryGetIpv4HeaderFromQueueDiscItem(item, ipHeader))
    {
        double dQueueMs = 0.0;
        auto it = g_enqueueTime.find(MakeKey(ipHeader));
        if (it != g_enqueueTime.end())
        {
            dQueueMs = (Simulator::Now().GetSeconds() - it->second) * 1000.0;
            g_enqueueTime.erase(it);
        }
        WriteQueueRow(dir, "DEQUEUE", ipHeader, dQueueMs);
    }
}
void QueueDiscDropHandler(int dir, Ptr<const QueueDiscItem> item)
{
    if (g_queueOcc[dir] > 0) g_queueOcc[dir]--;
    Ipv4Header ipHeader;
    if (TryGetIpv4HeaderFromQueueDiscItem(item, ipHeader))
    {
        g_enqueueTime.erase(MakeKey(ipHeader));
        WriteQueueRow(dir, "DROP", ipHeader, 0.0);
    }
}

// ================= TRACE RTT TCP THẬT =================
// Hook trực tiếp bộ ước lượng RTT của TCP tại tầng socket. 
void RttTraceHandler(std::string context, Time oldRtt, Time newRtt)
{
    g_lastRttMs = newRtt.GetMilliSeconds();

    csv
        << Simulator::Now().GetSeconds() << ","
        << "RTT_UPDATE" << ","
        << "," << "," << ","                       // direction, src_ip, dst_ip (không áp dụng)
        << "," << "," << "," << ","                 // protocol, tos, ttl, identification
        << "," << "," << "," << ","                 // fragment_offset, MF, DF, payload_size
        << "," << ","                                // tcp_ack_flag, tcp_seq
        << "," << ","                                // MỚI (v7): src_port, dst_port
        << "," << ","                                // queue_size, d_queue_ms
        << context << "," << g_lastRttMs
        << std::endl;
}

// ================= MAIN =================
int main(int argc, char *argv[])
{
    // SEED — mặc định = 10, đặt NGAY ĐẦU main(), trước khi khởi tạo

    uint32_t seed = 10;
    uint32_t run  = 1;
    std::string qdisc = "droptail";   // droptail | codel | fqcodel | pie | cake

    CommandLine cmd;
    cmd.AddValue("seed",  "RNG seed", seed);
    cmd.AddValue("run",   "RNG run number", run);
    cmd.AddValue("qdisc", "Co che hang doi tai bottleneck: droptail|codel|fqcodel|pie|cake|red|ared", qdisc);
    bool useAnim = false;   // v6b: mac dinh TAT NetAnim (chay song song nhieu lan se ghi chung 1 tep xml va rat nang)
    cmd.AddValue("anim", "Ghi tep NetAnim (true|false)", useAnim);
    cmd.Parse(argc, argv);

    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(run);

    double simTime = 180.0;

    // ── NHIỄU THỜI GIAN KHỞI ĐỘNG (start jitter) — BẮT BUỘC để n lần chạy

    Ptr<UniformRandomVariable> startJitter = CreateObject<UniformRandomVariable>();
    startJitter->SetAttribute("Min", DoubleValue(0.0));
    startJitter->SetAttribute("Max", DoubleValue(0.5));

    // ── (5) Giới hạn cửa sổ TCP = 16KB — set TRƯỚC khi tạo app/socket ──
    Config::SetDefault("ns3::TcpSocket::SndBufSize", UintegerValue(16384));
    Config::SetDefault("ns3::TcpSocket::RcvBufSize", UintegerValue(16384));

    Config::SetDefault("ns3::TcpSocket::SegmentSize", UintegerValue(1400));

    NodeContainer nodes;
    nodes.Create(50);

    InternetStackHelper stack;
    stack.Install(nodes);

    // ================= LINKS =================
    PointToPointHelper access;
    access.SetDeviceAttribute("DataRate", StringValue("20Mbps"));
    access.SetChannelAttribute("Delay", StringValue("5ms"));

    PointToPointHelper bottleneck;
    bottleneck.SetDeviceAttribute("DataRate", StringValue("10Mbps"));
    bottleneck.SetChannelAttribute("Delay", StringValue("50ms"));

    // ── (3) Hàng đợi tại bottleneck — DropTail (baseline) hoặc AQM ──

    access.DisableFlowControl();   // access link giữ nguyên DropTail thuần

    TrafficControlHelper tchBottleneck;
    bool useAqm = (qdisc != "droptail");

    if (qdisc == "droptail")
    {
        bottleneck.SetQueue("ns3::DropTailQueue<Packet>",
                             "MaxSize", QueueSizeValue(QueueSize("300p")));
        bottleneck.DisableFlowControl();
    }
    else if (qdisc == "codel")
    {
        // CoDel GỐC (RFC 8289) — dùng làm baseline "cổ điển dựa trên độ trễ mục tiêu cố định" 
        tchBottleneck.SetRootQueueDisc("ns3::CoDelQueueDisc",
                                        "MaxSize", QueueSizeValue(QueueSize("300p")),
                                        "Target", TimeValue(MilliSeconds(5)),
                                        "Interval", TimeValue(MilliSeconds(100)));
    }
    else if (qdisc == "fqcodel")
    {
        tchBottleneck.SetRootQueueDisc("ns3::FqCoDelQueueDisc",
                                        "MaxSize", QueueSizeValue(QueueSize("300p")));
    }
    else if (qdisc == "pie")
    {
        tchBottleneck.SetRootQueueDisc("ns3::PieQueueDisc",
                                        "MaxSize", QueueSizeValue(QueueSize("300p")));
    }
    else if (qdisc == "cake")
    {
        tchBottleneck.SetRootQueueDisc("ns3::FqCobaltQueueDisc",
                                        "MaxSize", QueueSizeValue(QueueSize("300p")));
    }
    else if (qdisc == "red")
    {
        tchBottleneck.SetRootQueueDisc("ns3::RedQueueDisc",
                                        "MaxSize", QueueSizeValue(QueueSize("300p")));
    }
    else if (qdisc == "ared")
    {

        tchBottleneck.SetRootQueueDisc("ns3::RedQueueDisc",
                                        "MaxSize", QueueSizeValue(QueueSize("300p")),
                                        "ARED", BooleanValue(true));
    }
    else
    {
        std::cerr << "[CANH BAO] --qdisc=" << qdisc
                  << " khong hop le (droptail|codel|fqcodel|pie|cake|red|ared). Dung droptail mac dinh.\n";
        bottleneck.SetQueue("ns3::DropTailQueue<Packet>",
                             "MaxSize", QueueSizeValue(QueueSize("300p")));
        bottleneck.DisableFlowControl();
        useAqm = false;
        qdisc = "droptail";
    }

    std::vector<NetDeviceContainer> devs;

    // 0–9 -> node 10  (N1–N10 -> N11)
    for (int i = 0; i < 10; i++)
        devs.push_back(access.Install(nodes.Get(i), nodes.Get(10)));

    // bottleneck 10–11 (N11–N12)
    NetDeviceContainer bottleneckDev =
        bottleneck.Install(nodes.Get(10), nodes.Get(11));

    // Cài queue disc AQM (nếu có) lên bottleneckDev NGAY sau khi tạo device,
    // trước khi gán địa chỉ IP (addr.Assign) theo đúng quy tắc ns-3.
    QueueDiscContainer bottleneckQdiscs;
    if (useAqm)
    {
        bottleneckQdiscs = tchBottleneck.Install(bottleneckDev);

        // dir 0 = hàng đợi thuộc bottleneckDev.Get(0) (chiều N11 -> N12)
        // dir 1 = hàng đợi thuộc bottleneckDev.Get(1) (chiều N12 -> N11)
        for (int dir = 0; dir < 2; dir++)
        {
            Ptr<QueueDisc> qd = bottleneckQdiscs.Get(dir);
            qd->TraceConnectWithoutContext("Enqueue", MakeBoundCallback(&QueueDiscEnqueueHandler, dir));
            qd->TraceConnectWithoutContext("Dequeue", MakeBoundCallback(&QueueDiscDequeueHandler, dir));
            qd->TraceConnectWithoutContext("Drop", MakeBoundCallback(&QueueDiscDropHandler, dir));
        }
    }
    else
    {
        for (int dir = 0; dir < 2; dir++)
        {
            Ptr<PointToPointNetDevice> p2p =
                DynamicCast<PointToPointNetDevice>(bottleneckDev.Get(dir));
            Ptr<Queue<Packet>> q = p2p->GetQueue();
            q->TraceConnectWithoutContext("Enqueue", MakeBoundCallback(&QueueEnqueueHandler, dir));
            q->TraceConnectWithoutContext("Dequeue", MakeBoundCallback(&QueueDequeueHandler, dir));
            q->TraceConnectWithoutContext("DropBeforeEnqueue", MakeBoundCallback(&QueueDropHandler, dir));
        }
    }

    // 12–49 -> node 11 (N13–N50 -> N12)
    for (int i = 12; i < 50; i++)
        devs.push_back(access.Install(nodes.Get(i), nodes.Get(11)));

    // ================= IP =================
    Ipv4AddressHelper addr;
    std::vector<Ipv4InterfaceContainer> ifs;

    int subnet = 1;
    for (auto &d : devs)
    {
        std::ostringstream net;
        net << "10.1." << subnet++ << ".0";
        addr.SetBase(net.str().c_str(), "255.255.255.0");
        ifs.push_back(addr.Assign(d));
    }

    addr.SetBase("10.1.100.0", "255.255.255.0");
    Ipv4InterfaceContainer bottleneckIf = addr.Assign(bottleneckDev);

    Ipv4GlobalRoutingHelper::PopulateRoutingTables();

    auto ifaceOfServerNode = [&](int nodeIdx) -> Ipv4Address {
        // nodeIdx trong [12,49] -> devs[10 + (nodeIdx-12)]
        int devIdx = 10 + (nodeIdx - 12);
        return ifs[devIdx].GetAddress(0);
    };

    // ================= TRAFFIC (v4 — 300 luồng, 3 lớp Mice/Sheep/Elephant) =====

    const int NUM_FLOWS_PER_CLASS = 100;   // 100 Mice + 100 Sheep + 100 Elephant = 300 luồng
    const int NUM_CLIENT_NODES    = 10;    // nốt 0..9   (N1..N10)
    const int NUM_SERVER_NODES    = 38;    // nốt 12..49 (N13..N50)

     Ptr<UniformRandomVariable> sheepRateRv = CreateObject<UniformRandomVariable>();
    sheepRateRv->SetAttribute("Min", DoubleValue(30.0));   // kbps
    sheepRateRv->SetAttribute("Max", DoubleValue(80.0));   // kbps

    Ptr<UniformRandomVariable> miceRateRv = CreateObject<UniformRandomVariable>();
    miceRateRv->SetAttribute("Min", DoubleValue(40.0));    // kbps
    miceRateRv->SetAttribute("Max", DoubleValue(120.0));   // kbps

    // ---- Elephant: TCP BulkSend, không giới hạn dung lượng, chạy gần suốt 180s 
    auto installElephantFlow = [&](int clientNode, int serverNode, uint16_t port)
    {
        PacketSinkHelper sink("ns3::TcpSocketFactory",
                               InetSocketAddress(Ipv4Address::GetAny(), port));
        sink.Install(nodes.Get(serverNode));

        BulkSendHelper tcp("ns3::TcpSocketFactory",
                            InetSocketAddress(ifaceOfServerNode(serverNode), port));
        tcp.SetAttribute("SendSize", UintegerValue(1200));
        tcp.SetAttribute("MaxBytes", UintegerValue(0));   // không giới hạn dung lượng

        auto app = tcp.Install(nodes.Get(clientNode));
        app.Start(Seconds(1.0 + startJitter->GetValue()));
        app.Stop(Seconds(simTime));
    };

    auto installSheepFlow = [&](int clientNode, int serverNode, uint16_t port)
    {
        PacketSinkHelper sink("ns3::UdpSocketFactory",
                               InetSocketAddress(Ipv4Address::GetAny(), port));
        sink.Install(nodes.Get(serverNode));

        OnOffHelper sheep("ns3::UdpSocketFactory",
                           InetSocketAddress(ifaceOfServerNode(serverNode), port));
        uint32_t rateKbps = static_cast<uint32_t>(sheepRateRv->GetValue());
        sheep.SetAttribute("DataRate", DataRateValue(DataRate(std::to_string(rateKbps) + "kbps")));
        sheep.SetAttribute("PacketSize", UintegerValue(600));   // trong khoảng Sheep 372-1008B
        sheep.SetAttribute("OnTime",  StringValue("ns3::ExponentialRandomVariable[Mean=0.5]"));
        sheep.SetAttribute("OffTime", StringValue("ns3::ExponentialRandomVariable[Mean=0.15]"));

        auto app = sheep.Install(nodes.Get(clientNode));
        app.Start(Seconds(1.0 + startJitter->GetValue()));
        app.Stop(Seconds(simTime));
    };

    auto installMiceFlow = [&](int clientNode, int serverNode, uint16_t port)
    {
        PacketSinkHelper sink("ns3::UdpSocketFactory",
                               InetSocketAddress(Ipv4Address::GetAny(), port));
        sink.Install(nodes.Get(serverNode));

        OnOffHelper mice("ns3::UdpSocketFactory",
                          InetSocketAddress(ifaceOfServerNode(serverNode), port));
        uint32_t rateKbps = static_cast<uint32_t>(miceRateRv->GetValue());
        mice.SetAttribute("DataRate", DataRateValue(DataRate(std::to_string(rateKbps) + "kbps")));
        mice.SetAttribute("PacketSize", UintegerValue(150));   // dưới ngưỡng Mice 372B
        mice.SetAttribute("OnTime",  StringValue("ns3::ExponentialRandomVariable[Mean=0.03]"));
        mice.SetAttribute("OffTime", StringValue("ns3::ExponentialRandomVariable[Mean=0.17]"));

        auto app = mice.Install(nodes.Get(clientNode));
        app.Start(Seconds(1.0 + startJitter->GetValue()));
        app.Stop(Seconds(simTime));
    };

    // ---- Cài đặt 300 luồng
    // không xung đột với nhau dù chung node.
    uint16_t elephantBasePort = 20000;
    uint16_t sheepBasePort    = 21000;
    uint16_t miceBasePort     = 22000;

    for (int i = 0; i < NUM_FLOWS_PER_CLASS; i++)
    {
        int clientNode = i % NUM_CLIENT_NODES;          // 0..9,  xoay vòng
        int serverNode = 12 + (i % NUM_SERVER_NODES);    // 12..49, xoay vòng

        installElephantFlow(clientNode, serverNode, elephantBasePort + i);
        installSheepFlow(clientNode, serverNode, sheepBasePort + i);
        installMiceFlow(clientNode, serverNode, miceBasePort + i);
    }

    // ================= CSV (1 FILE DUY NHẤT) =================

    std::string baseTag = qdisc + "_seed" + std::to_string(seed) + "_run" + std::to_string(run);
    std::string csvFileName = "out_ip_header_" + baseTag + ".csv";

    csv.open(csvFileName);
    csv << "Timestamp,event_type,direction,src_ip,dst_ip,protocol,tos,ttl,"
           "identification,fragment_offset,MF,DF,payload_size,tcp_ack_flag,tcp_seq,"
           "src_port,dst_port,"
           "queue_size,d_queue_ms,rtt_context,rtt_ms"
        << std::endl;

    Config::Connect(
        "/NodeList/*/$ns3::Ipv4L3Protocol/Tx",
        MakeCallback(&TraceIpHeaderTx));

    Config::Connect(
        "/NodeList/*/$ns3::Ipv4L3Protocol/Rx",
        MakeCallback(&TraceIpHeaderRx));

     Simulator::Schedule(Seconds(1.05), [](){
        Config::Connect(
            "/NodeList/*/$ns3::TcpL4Protocol/SocketList/*/RTT",
            MakeCallback(&RttTraceHandler));
    });

    // ================= NETANIM =================
    std::unique_ptr<AnimationInterface> animPtr;
    if (useAnim)
    {
        animPtr = std::make_unique<AnimationInterface>("simulation_la50_v2.xml");
        AnimationInterface &anim = *animPtr;
        anim.EnablePacketMetadata(true);

        for (int i = 0; i < 10; i++)
            anim.SetConstantPosition(nodes.Get(i), 0, 100 - i * 10);

        anim.SetConstantPosition(nodes.Get(10), 50, 50);
        anim.SetConstantPosition(nodes.Get(11), 150, 50);

        for (int i = 12; i < 50; i++)
            anim.SetConstantPosition(nodes.Get(i), 200, 100 - (i - 12) * 3);

        anim.UpdateNodeDescription(nodes.Get(10), "Router-1 (N11)");
        anim.UpdateNodeDescription(nodes.Get(11), "Router-2 (N12)");

        anim.SetMaxPktsPerTraceFile(100000);
    }

    // ================= RUN =================
    Simulator::Stop(Seconds(simTime));
    Simulator::Run();

    Simulator::Destroy();
    csv.close();

    std::cout << "Simulation completed! (qdisc=" << qdisc
               << ", seed=" << seed << ", run=" << run << ")\n";
    std::cout << "- CSV (1 file duy nhat, gop TX/RX/ENQUEUE/DEQUEUE/DROP/RTT_UPDATE): "
              << csvFileName << "\n";
    if (useAnim) std::cout << "- Animation: simulation_la50_v2.xml\n";
    std::cout << "- Bottleneck queue: 300p, qdisc=" << qdisc << "\n";
    std::cout << "- TCP window: SndBufSize=RcvBufSize=16384 bytes (16KB)\n";
    std::cout << "- Tong so luong: " << (NUM_FLOWS_PER_CLASS * 3)
              << " (client N1-N10, server N13-N50, xoay vong, deu qua bottleneck)\n";
    std::cout << "  + Elephant: " << NUM_FLOWS_PER_CLASS
              << " luong TCP BulkSend lien tuc, SendSize=1200B\n";
    std::cout << "  + Sheep   : " << NUM_FLOWS_PER_CLASS
              << " luong UDP OnOff, 30-80kbps khi ON, PacketSize=600B, duty~0.77\n";
    std::cout << "  + Mice    : " << NUM_FLOWS_PER_CLASS
              << " luong UDP OnOff, 40-120kbps khi ON, PacketSize=150B, duty~0.15\n";

    return 0;
}
