/*
 * Experimental GLB preview for QElectroTech.
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * Deliberately uses Qt Widgets/Gui only. It displays the actual triangulated
 * model with an orthographic camera and a software depth buffer. No CAD files
 * are sent anywhere; no WebEngine or Qt Quick 3D runtime is required.
 */
#ifndef QET3DPREVIEW_H
#define QET3DPREVIEW_H

#include <QByteArray>
#include <QColor>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QMatrix4x4>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainter>
#include <QPushButton>
#include <QQuaternion>
#include <QVector3D>
#include <QVBoxLayout>
#include <QWheelEvent>
#include <QWidget>
#include <QtEndian>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>
#include <utility>

namespace QetPreview3D {

struct Triangle {
    QVector3D p[3];
    QColor color;
};
struct Model {
    std::vector<Triangle> triangles;
    QVector3D low, high;
};

inline void require(bool condition, const char *reason)
{
    if (!condition) throw std::runtime_error(reason);
}

inline quint32 word(const QByteArray &b, qsizetype pos)
{
    require(pos >= 0 && pos <= b.size() - 4, "Truncated GLB");
    return qFromLittleEndian<quint32>(reinterpret_cast<const uchar *>(b.constData() + pos));
}

inline float float32(const QByteArray &b, qsizetype pos)
{
    const quint32 bits = word(b, pos);
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    require(std::isfinite(v), "Invalid floating-point coordinate");
    return v;
}

inline QJsonObject item(const QJsonArray &array, int index)
{
    require(index >= 0 && index < array.size() && array.at(index).isObject(),
            "Invalid glTF object index");
    return array.at(index).toObject();
}

struct Access {
    qint64 offset, stride, count;
    int type, components;
};

inline Access accessor(const QJsonObject &root, int ix, const QByteArray &bin)
{
    const auto a = item(root.value("accessors").toArray(), ix);
    require(!a.contains("sparse"), "Sparse accessors are not supported");
    const auto v = item(root.value("bufferViews").toArray(), a.value("bufferView").toInt(-1));
    require(v.value("buffer").toInt(-1) == 0, "Only embedded GLB binary buffers are supported");
    const int type = a.value("componentType").toInt();
    const int bytes = type == 5121 ? 1 : type == 5123 ? 2 : (type == 5125 || type == 5126) ? 4 : 0;
    require(bytes > 0, "Unsupported accessor component type");
    const QString shape = a.value("type").toString();
    const int components = shape == QStringLiteral("SCALAR") ? 1 : shape == QStringLiteral("VEC3") ? 3 : 0;
    require(components > 0, "Unsupported accessor shape");
    const qint64 viewOffset = v.value("byteOffset").toInt(0);
    const qint64 relative = a.value("byteOffset").toInt(0);
    const qint64 count = a.value("count").toInt(-1);
    const qint64 stride = v.value("byteStride").toInt(bytes * components);
    const qint64 viewSize = v.value("byteLength").toInt(-1);
    require(viewOffset >= 0 && relative >= 0 && count > 0 && count <= 3000000 &&
            stride >= bytes * components && stride <= 252 && viewSize >= 0 &&
            viewOffset + viewSize <= bin.size() &&
            relative + (count - 1) * stride + bytes * components <= viewSize,
            "Accessor extends outside its GLB buffer");
    return {viewOffset + relative, stride, count, type, components};
}

inline quint32 indexAt(const QByteArray &bin, const Access &a, qint64 i)
{
    const qsizetype p = qsizetype(a.offset + i * a.stride);
    const auto *bytes = reinterpret_cast<const uchar *>(bin.constData() + p);
    if (a.type == 5121) return *bytes;
    if (a.type == 5123) return qFromLittleEndian<quint16>(bytes);
    if (a.type == 5125) return qFromLittleEndian<quint32>(bytes);
    throw std::runtime_error("Unsupported index type");
}

inline QMatrix4x4 localTransform(const QJsonObject &node)
{
    QMatrix4x4 m;
    const auto arr = node.value("matrix").toArray();
    if (arr.size() == 16) {
        for (int col = 0; col < 4; ++col)
            for (int row = 0; row < 4; ++row)
                m(row, col) = float(arr.at(col * 4 + row).toDouble());
        return m;
    }
    const auto t = node.value("translation").toArray();
    const auto r = node.value("rotation").toArray();
    const auto s = node.value("scale").toArray();
    if (t.size() == 3) m.translate(float(t[0].toDouble()), float(t[1].toDouble()), float(t[2].toDouble()));
    if (r.size() == 4) {
        const QQuaternion q(float(r[3].toDouble()), float(r[0].toDouble()),
                            float(r[1].toDouble()), float(r[2].toDouble()));
        m.rotate(q.normalized());
    }
    if (s.size() == 3) m.scale(float(s[0].toDouble()), float(s[1].toDouble()), float(s[2].toDouble()));
    return m;
}

inline QColor materialColor(const QJsonObject &root, int index)
{
    if (index < 0) return QColor(143, 157, 170);
    const auto m = item(root.value("materials").toArray(), index);
    const auto c = m.value("pbrMetallicRoughness").toObject().value("baseColorFactor").toArray();
    if (c.size() < 3) return QColor(143, 157, 170);
    // glTF factors are linear; convert to sRGB for the display.
    auto channel = [](double x) {
        return float(std::pow(std::clamp(x, 0.0, 1.0), 1.0 / 2.2));
    };
    return QColor::fromRgbF(channel(c[0].toDouble()), channel(c[1].toDouble()), channel(c[2].toDouble()));
}

inline Model loadGlb(const QString &path)
{
    QFile file(path);
    require(file.open(QIODevice::ReadOnly), "Cannot open GLB file");
    require(file.size() >= 20 && file.size() <= 150 * 1024 * 1024, "Unsupported GLB file size");
    const QByteArray bytes = file.readAll();
    require(word(bytes, 0) == 0x46546c67 && word(bytes, 4) == 2 &&
            word(bytes, 8) == quint32(bytes.size()), "Expected a valid GLB 2.0 file");
    QByteArray json, bin;
    qsizetype p = 12;
    while (p + 8 <= bytes.size()) {
        const quint32 len = word(bytes, p);
        const quint32 typ = word(bytes, p + 4);
        p += 8;
        require(qint64(p) + len <= bytes.size(), "Invalid GLB chunk length");
        if (typ == 0x4e4f534a) json = bytes.mid(p, len);
        else if (typ == 0x004e4942) bin = bytes.mid(p, len);
        p += len;
    }
    require(!json.isEmpty() && !bin.isEmpty(), "GLB has no embedded geometry");
    QJsonParseError err;
    const auto doc = QJsonDocument::fromJson(json, &err);
    require(err.error == QJsonParseError::NoError && doc.isObject(), "Invalid GLB JSON");
    const auto root = doc.object();
    const auto nodes = root.value("nodes").toArray();
    const auto meshes = root.value("meshes").toArray();
    auto scene = item(root.value("scenes").toArray(), root.value("scene").toInt(0));
    Model out;
    int visits = 0;
    std::function<void(int, const QMatrix4x4 &, int)> visit;
    visit = [&](int ni, const QMatrix4x4 &parent, int depth) {
        require(depth < 64 && ++visits < 20000, "Invalid or excessively complex node hierarchy");
        const auto node = item(nodes, ni);
        const QMatrix4x4 transform = parent * localTransform(node);
        if (node.contains("mesh")) {
            const auto mesh = item(meshes, node.value("mesh").toInt(-1));
            for (const auto &pv : mesh.value("primitives").toArray()) {
                const auto prim = pv.toObject();
                require(prim.value("mode").toInt(4) == 4, "Only triangle meshes are supported");
                const Access positions = accessor(root, prim.value("attributes").toObject().value("POSITION").toInt(-1), bin);
                require(positions.type == 5126 && positions.components == 3, "Positions must be float VEC3");
                std::vector<QVector3D> vertices;
                vertices.reserve(size_t(positions.count));
                for (qint64 i = 0; i < positions.count; ++i) {
                    const qsizetype pos = qsizetype(positions.offset + positions.stride * i);
                    const QVector3D v = transform.map(QVector3D(float32(bin, pos), float32(bin, pos + 4), float32(bin, pos + 8)));
                    require(std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z()), "Invalid node transform");
                    vertices.push_back(v);
                }
                const bool indexed = prim.contains("indices");
                Access ids{};
                if (indexed) {
                    ids = accessor(root, prim.value("indices").toInt(-1), bin);
                    require(ids.components == 1 && ids.type != 5126, "Invalid index accessor");
                }
                const qint64 count = indexed ? ids.count : positions.count;
                require(count % 3 == 0 && out.triangles.size() + size_t(count / 3) <= 300000, "Model exceeds the preview triangle limit");
                const QColor color = materialColor(root, prim.value("material").toInt(-1));
                for (qint64 i = 0; i < count; i += 3) {
                    Triangle t;
                    t.color = color;
                    for (int k = 0; k < 3; ++k) {
                        const quint32 index = indexed ? indexAt(bin, ids, i + k) : quint32(i + k);
                        require(index < vertices.size(), "Triangle index outside vertex array");
                        t.p[k] = vertices[index];
                    }
                    out.triangles.push_back(t);
                }
            }
        }
        for (const auto &child : node.value("children").toArray()) visit(child.toInt(-1), transform, depth + 1);
    };
    QMatrix4x4 identity;
    for (const auto &node : scene.value("nodes").toArray()) visit(node.toInt(-1), identity, 0);
    require(!out.triangles.empty(), "No triangles found");
    out.low = out.high = out.triangles.front().p[0];
    for (const auto &t : out.triangles) for (const auto &v : t.p) {
        out.low.setX(std::min(out.low.x(), v.x())); out.high.setX(std::max(out.high.x(), v.x()));
        out.low.setY(std::min(out.low.y(), v.y())); out.high.setY(std::max(out.high.y(), v.y()));
        out.low.setZ(std::min(out.low.z(), v.z())); out.high.setZ(std::max(out.high.z(), v.z()));
    }
    require(std::isfinite((out.high - out.low).length()) && (out.high - out.low).length() > 0, "Model has invalid dimensions");
    return out;
}

class Canvas final : public QWidget {
public:
    explicit Canvas(QWidget *parent = nullptr) : QWidget(parent)
    {
        setMinimumSize(250, 210);
        setToolTip(tr("Left drag: orbit; right drag: pan; wheel: zoom"));
    }
    void setModel(Model model)
    {
        m = std::move(model);
        reset();
    }
    void setAngles(float y, float p) { yaw = y; pitch = p; update(); }
    void reset() { yaw = -32; pitch = 24; zoom = 1; pan = {}; update(); }
protected:
    void mousePressEvent(QMouseEvent *e) override { previous = e->position(); e->accept(); }
    void mouseMoveEvent(QMouseEvent *e) override
    {
        const QPointF delta = e->position() - previous;
        previous = e->position();
        if (e->buttons() & Qt::LeftButton) {
            yaw += float(delta.x() * .55); pitch += float(delta.y() * .55);
            update();
        } else if (e->buttons() & Qt::RightButton) { pan += delta; update(); }
    }
    void wheelEvent(QWheelEvent *e) override
    {
        zoom = std::clamp(zoom * float(std::pow(1.0015, e->angleDelta().y())), .08f, 20.f);
        update(); e->accept();
    }
    void paintEvent(QPaintEvent *) override
    {
        QPainter painter(this);
        painter.fillRect(rect(), QColor(229, 234, 239));
        if (m.triangles.empty()) {
            painter.setPen(QColor(68, 84, 98));
            painter.drawText(rect().adjusted(12, 12, -12, -12), Qt::AlignCenter | Qt::TextWordWrap,
                             tr("Open a local GLB model to see it here."));
            return;
        }
        // Render at at most 900 pixels in either direction. A true depth
        // buffer avoids the incorrect overlapping faces of painter sorting.
        const float factor = std::min(1.f, 900.f / float(std::max(width(), height())));
        const int W = std::max(1, int(width() * factor)), H = std::max(1, int(height() * factor));
        QImage image(W, H, QImage::Format_RGB32);
        if (image.isNull()) return;
        image.fill(qRgb(229, 234, 239));
        std::vector<float> zbuf(size_t(W) * size_t(H), -std::numeric_limits<float>::infinity());
        const QVector3D center = (m.low + m.high) * .5f;
        const float diameter = (m.high - m.low).length();
        const float scale = std::min(W, H) * .83f * zoom / diameter;
        QMatrix4x4 rotation;
        rotation.rotate(pitch, 1, 0, 0);
        rotation.rotate(yaw, 0, 1, 0);
        const QVector3D light = QVector3D(-.35f, .55f, 1.f).normalized();
        struct V { float x,y,z; };
        auto edge = [](const V &a,const V &b,float x,float y) { return (b.x-a.x)*(y-a.y)-(b.y-a.y)*(x-a.x); };
        for (const auto &t : m.triangles) {
            QVector3D r[3]; V v[3];
            for (int k = 0; k < 3; ++k) {
                r[k] = rotation.mapVector(t.p[k]-center);
                v[k] = {W*.5f + float(pan.x())*factor + r[k].x()*scale,
                        H*.5f + float(pan.y())*factor - r[k].y()*scale,
                        r[k].z()};
            }
            const float area = edge(v[0],v[1],v[2].x,v[2].y);
            if (std::abs(area) < 1e-6f) continue;
            const int x0 = std::max(0,int(std::floor(std::max(-1.f,std::min({v[0].x,v[1].x,v[2].x})))));
            const int y0 = std::max(0,int(std::floor(std::max(-1.f,std::min({v[0].y,v[1].y,v[2].y})))));
            const int x1 = std::min(W-1,int(std::ceil(std::min(float(W),std::max({v[0].x,v[1].x,v[2].x})))));
            const int y1 = std::min(H-1,int(std::ceil(std::min(float(H),std::max({v[0].y,v[1].y,v[2].y})))));
            if (x1 < x0 || y1 < y0) continue;
            QVector3D normal = QVector3D::crossProduct(r[1]-r[0],r[2]-r[0]).normalized();
            if (normal.z() < 0) normal = -normal;
            const float shade = .42f + .58f * std::max(0.f,QVector3D::dotProduct(normal,light));
            const QRgb rgb = qRgb(int(t.color.red()*shade),int(t.color.green()*shade),int(t.color.blue()*shade));
            for (int y=y0; y<=y1; ++y) {
                auto *pixels = reinterpret_cast<QRgb *>(image.scanLine(y));
                for (int x=x0; x<=x1; ++x) {
                    const float px=x+.5f, py=y+.5f;
                    const float a=edge(v[1],v[2],px,py)/area, b=edge(v[2],v[0],px,py)/area, c=1-a-b;
                    if (a < -0.00001f || b < -0.00001f || c < -0.00001f) continue;
                    const float z=a*v[0].z+b*v[1].z+c*v[2].z;
                    float &previousZ=zbuf[size_t(y)*size_t(W)+size_t(x)];
                    if (z>previousZ) { previousZ=z; pixels[x]=rgb; }
                }
            }
        }
        painter.setRenderHint(QPainter::SmoothPixmapTransform);
        painter.drawImage(rect(),image);
    }
private:
    Model m;
    float yaw = -32, pitch = 24, zoom = 1;
    QPointF previous, pan;
};

class Preview final : public QWidget {
public:
    explicit Preview(QWidget *parent = nullptr) : QWidget(parent)
    {
        auto *layout = new QVBoxLayout(this);
        auto *open = new QPushButton(tr("Open GLB…"), this);
        layout->addWidget(open);
        auto *views = new QHBoxLayout;
        canvas = new Canvas(this);
        auto addView = [this,views](const QString &name, float yaw, float pitch) {
            auto *b = new QPushButton(name,this);
            views->addWidget(b);
            connect(b,&QPushButton::clicked,this,[this,yaw,pitch]() { canvas->setAngles(yaw,pitch); });
        };
        addView(tr("Front"),0,0);
        addView(tr("Right"),-90,0);
        addView(tr("Top"),0,90);
        auto *reset = new QPushButton(tr("Fit / ISO"),this);
        views->addWidget(reset);
        connect(reset,&QPushButton::clicked,canvas,[this](){canvas->reset();});
        layout->addLayout(views);
        layout->addWidget(canvas,1);
        info = new QLabel(tr("No model loaded"),this);
        info->setWordWrap(true);
        layout->addWidget(info);
        auto *help = new QLabel(tr("Left drag: orbit · Right drag: pan · Wheel: zoom"),this);
        help->setWordWrap(true);
        layout->addWidget(help);
        connect(open,&QPushButton::clicked,this,[this]() {
            const auto path = QFileDialog::getOpenFileName(this,tr("Open 3D model"),QString(),tr("Binary glTF (*.glb)"));
            if (path.isEmpty()) return;
            try {
                auto model = loadGlb(path);
                const QVector3D mm = (model.high-model.low)*1000.f;
                const auto name = QFileInfo(path).fileName();
                info->setText(tr("%1\nX/Y/Z: %2 × %3 × %4 mm · %5 triangles")
                    .arg(name).arg(mm.x(),0,'f',2).arg(mm.y(),0,'f',2).arg(mm.z(),0,'f',2)
                    .arg(qulonglong(model.triangles.size())));
                canvas->setModel(std::move(model));
            } catch (const std::exception &e) {
                QMessageBox::warning(this,tr("3D preview"),QString::fromUtf8(e.what()));
            }
        });
    }
private:
    Canvas *canvas = nullptr;
    QLabel *info = nullptr;
};

} // namespace QetPreview3D
#endif
