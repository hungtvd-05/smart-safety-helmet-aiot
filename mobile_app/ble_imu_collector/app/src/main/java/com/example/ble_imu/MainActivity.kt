package com.example.ble_imu

import android.Manifest
import android.annotation.SuppressLint
import android.bluetooth.*
import android.bluetooth.le.ScanCallback
import android.bluetooth.le.ScanResult
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.View
import android.widget.*
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import org.json.JSONObject
import java.util.*

@SuppressLint("MissingPermission")
class MainActivity : AppCompatActivity() {

    // UUID BLE tương thích với ESP32-S3
    private val SERVICE_UUID = UUID.fromString("4fafc201-1fb5-459e-8fcc-c5c9c331914b")
    private val CHARACTERISTIC_UUID = UUID.fromString("beb5483e-36e1-4688-b7f5-ea07361b26a8")
    private val CCCD_UUID = UUID.fromString("00002902-0000-1000-8000-00805f9b34fb")

    // BLE Objects
    private val bluetoothAdapter: BluetoothAdapter? by lazy {
        val manager = getSystemService(Context.BLUETOOTH_SERVICE) as? BluetoothManager
        manager?.adapter
    }
    private var bluetoothGatt: BluetoothGatt? = null
    private var targetCharacteristic: BluetoothGattCharacteristic? = null
    private var isScanning = false
    private var isConnected = false

    // UI Elements
    private lateinit var tvConnectionStatus: TextView
    private lateinit var btnScan: Button
    private lateinit var btnDisconnect: Button
    private lateinit var etSubject: EditText

    // Telemetry UI
    private lateinit var tvStateBadge: TextView
    private lateinit var tvImuStatus: TextView
    private lateinit var tvSdStatus: TextView
    private lateinit var tvHz: TextView
    private lateinit var tvMag: TextView
    private lateinit var tvRows: TextView
    private lateinit var tvTimer: TextView
    private lateinit var tvStatusMsg: TextView
    private lateinit var tvSavedResult: TextView

    // Fall UI
    private lateinit var spinnerFallSubtype: Spinner
    private lateinit var spinnerFallWin: Spinner
    private lateinit var etFallThr: EditText
    private lateinit var btnArmFall: Button
    private lateinit var btnTrigFall: Button
    private lateinit var btnCancelFall: Button
    private lateinit var layoutFallPending: LinearLayout
    private lateinit var btnSaveFall: Button
    private lateinit var btnDiscardFall: Button

    // Continuous UI
    private lateinit var btnRecRun: Button
    private lateinit var btnRecWalk: Button
    private lateinit var spinnerOtherSubtype: Spinner
    private lateinit var btnRecOther: Button
    private lateinit var btnStopRec: Button

    // Timer đếm giờ phía Android (không tốn CPU của ESP32)
    private val timerHandler = Handler(Looper.getMainLooper())
    private var timerStartTime: Long = 0L
    private var isTimerRunning = false
    private val timerRunnable = object : Runnable {
        override fun run() {
            if (isTimerRunning) {
                val elapsed = SystemClock.elapsedRealtime() - timerStartTime
                val sec = elapsed / 1000.0
                tvTimer.text = "Thời gian: %.1fs".format(Locale.US, sec)
                timerHandler.postDelayed(this, 100)
            }
        }
    }

    // Mapping dữ liệu Spinner
    private val fallSubtypes = listOf(
        "Ngã về trước" to "forward",
        "Ngã ra sau" to "backward",
        "Ngã sang trái" to "left",
        "Ngã sang phải" to "right",
        "Trượt chân" to "slip",
        "Vấp ngã" to "trip",
        "Khuỵu / ngất" to "slump"
    )

    private val fallWindows = listOf(
        "2.5 s" to 2500,
        "2.56 s" to 2560,
        "2.66 s" to 2660,
        "3.0 s" to 3000,
        "4.0 s" to 4000
    )

    private val otherSubtypes = listOf(
        "Ngồi" to "sit",
        "Đứng" to "stand",
        "Lên/xuống cầu thang" to "stairs",
        "Cúi người" to "bend",
        "Nâng vật nặng" to "lift",
        "Leo thang" to "ladder",
        "Nhảy xuống bậc" to "jumpstep",
        "Nằm" to "lie",
        "Thao tác làm việc" to "work",
        "Loạng choạng" to "stumble",
        "Khác" to "misc"
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        initViews()
        setupSpinners()
        setupListeners()
        checkPermissions()
    }

    private fun initViews() {
        tvConnectionStatus = findViewById(R.id.tvConnectionStatus)
        btnScan = findViewById(R.id.btnScan)
        btnDisconnect = findViewById(R.id.btnDisconnect)
        etSubject = findViewById(R.id.etSubject)

        tvStateBadge = findViewById(R.id.tvStateBadge)
        tvImuStatus = findViewById(R.id.tvImuStatus)
        tvSdStatus = findViewById(R.id.tvSdStatus)
        tvHz = findViewById(R.id.tvHz)
        tvMag = findViewById(R.id.tvMag)
        tvRows = findViewById(R.id.tvRows)
        tvTimer = findViewById(R.id.tvTimer)
        tvStatusMsg = findViewById(R.id.tvStatusMsg)
        tvSavedResult = findViewById(R.id.tvSavedResult)

        spinnerFallSubtype = findViewById(R.id.spinnerFallSubtype)
        spinnerFallWin = findViewById(R.id.spinnerFallWin)
        etFallThr = findViewById(R.id.etFallThr)
        btnArmFall = findViewById(R.id.btnArmFall)
        btnTrigFall = findViewById(R.id.btnTrigFall)
        btnCancelFall = findViewById(R.id.btnCancelFall)
        layoutFallPending = findViewById(R.id.layoutFallPending)
        btnSaveFall = findViewById(R.id.btnSaveFall)
        btnDiscardFall = findViewById(R.id.btnDiscardFall)

        btnRecRun = findViewById(R.id.btnRecRun)
        btnRecWalk = findViewById(R.id.btnRecWalk)
        spinnerOtherSubtype = findViewById(R.id.spinnerOtherSubtype)
        btnRecOther = findViewById(R.id.btnRecOther)
        btnStopRec = findViewById(R.id.btnStopRec)
    }

    private fun setupSpinners() {
        // Fall Subtypes
        val fallAdapter = ArrayAdapter(
            this,
            android.R.layout.simple_spinner_item,
            fallSubtypes.map { it.first }
        )
        fallAdapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        spinnerFallSubtype.adapter = fallAdapter

        // Fall Windows
        val winAdapter = ArrayAdapter(
            this,
            android.R.layout.simple_spinner_item,
            fallWindows.map { it.first }
        )
        winAdapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        spinnerFallWin.adapter = winAdapter
        spinnerFallWin.setSelection(3) // Mặc định 3.0 s

        // Other Subtypes
        val otherAdapter = ArrayAdapter(
            this,
            android.R.layout.simple_spinner_item,
            otherSubtypes.map { it.first }
        )
        otherAdapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        spinnerOtherSubtype.adapter = otherAdapter
    }

    private fun setupListeners() {
        btnScan.setOnClickListener { startScan() }
        btnDisconnect.setOnClickListener { disconnectDevice() }

        // Fall Buttons
        btnArmFall.setOnClickListener {
            val sub = fallSubtypes[spinnerFallSubtype.selectedItemPosition].second
            val win = fallWindows[spinnerFallWin.selectedItemPosition].second
            val thr = etFallThr.text.toString().toFloatOrNull() ?: 2.5f
            val subj = cleanSubject()

            tvSavedResult.text = ""
            sendCommand(JSONObject().apply {
                put("cmd", "fall_arm")
                put("subtype", sub)
                put("subject", subj)
                put("ms", win)
                put("thr", thr)
            })
        }

        btnTrigFall.setOnClickListener {
            sendCommand(JSONObject().apply { put("cmd", "fall_trig") })
        }

        btnCancelFall.setOnClickListener {
            sendCommand(JSONObject().apply { put("cmd", "fall_cancel") })
        }

        btnSaveFall.setOnClickListener {
            sendCommand(JSONObject().apply { put("cmd", "fall_save") })
        }

        btnDiscardFall.setOnClickListener {
            sendCommand(JSONObject().apply { put("cmd", "fall_discard") })
            tvSavedResult.text = "Đã bỏ qua mẫu vừa thu."
        }

        // Continuous Recording Buttons
        btnRecRun.setOnClickListener {
            startContinuousRec("run", "normal")
        }

        btnRecWalk.setOnClickListener {
            startContinuousRec("walk", "normal")
        }

        btnRecOther.setOnClickListener {
            val sub = otherSubtypes[spinnerOtherSubtype.selectedItemPosition].second
            startContinuousRec("other", sub)
        }

        btnStopRec.setOnClickListener {
            sendCommand(JSONObject().apply { put("cmd", "rec_stop") })
        }
    }

    private fun startContinuousRec(label: String, subtype: String) {
        tvSavedResult.text = ""
        val subj = cleanSubject()
        sendCommand(JSONObject().apply {
            put("cmd", "rec_start")
            put("label", label)
            put("subtype", subtype)
            put("subject", subj)
        })
    }

    private fun cleanSubject(): String {
        val s = etSubject.text.toString().trim()
        return if (s.isNotEmpty()) s.replace(Regex("[^a-zA-Z0-9-]"), "") else "W01"
    }

    // ==================== BLE SCAN & CONNECT ====================

    private fun checkPermissions(): Boolean {
        val permissions = mutableListOf<String>()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            permissions.add(Manifest.permission.BLUETOOTH_SCAN)
            permissions.add(Manifest.permission.BLUETOOTH_CONNECT)
        } else {
            permissions.add(Manifest.permission.ACCESS_FINE_LOCATION)
        }

        val needed = permissions.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }

        return if (needed.isNotEmpty()) {
            ActivityCompat.requestPermissions(this, needed.toTypedArray(), 101)
            false
        } else {
            true
        }
    }

    private fun startScan() {
        if (!checkPermissions()) return

        if (bluetoothAdapter == null) {
            Toast.makeText(this, "Thiết bị không hỗ trợ Bluetooth!", Toast.LENGTH_SHORT).show()
            return
        }

        if (!bluetoothAdapter!!.isEnabled) {
            Toast.makeText(this, "Vui lòng BẬT Bluetooth trên điện thoại!", Toast.LENGTH_LONG).show()
            tvConnectionStatus.text = "Bluetooth đang TẮT. Hãy bật Bluetooth và thử lại."
            return
        }

        // Kiểm tra Vị trí (GPS) nếu là Android 11 trở xuống
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) {
            val locManager = getSystemService(Context.LOCATION_SERVICE) as? android.location.LocationManager
            val isGpsOn = locManager?.isProviderEnabled(android.location.LocationManager.GPS_PROVIDER) == true ||
                          locManager?.isProviderEnabled(android.location.LocationManager.NETWORK_PROVIDER) == true
            if (!isGpsOn) {
                Toast.makeText(this, "Vui lòng BẬT ĐỊNH VỊ (GPS) để quét BLE!", Toast.LENGTH_LONG).show()
            }
        }

        val scanner = bluetoothAdapter?.bluetoothLeScanner
        if (scanner == null) {
            Toast.makeText(this, "Không thể khởi tạo bộ quét Bluetooth!", Toast.LENGTH_SHORT).show()
            return
        }

        if (isScanning) return
        isScanning = true
        btnScan.isEnabled = false
        tvConnectionStatus.text = "Đang quét tìm 'FallLogger_BLE'..."

        // Tự động dừng quét sau 10s nếu không tìm thấy
        Handler(Looper.getMainLooper()).postDelayed({
            if (isScanning) {
                stopScan()
                tvConnectionStatus.text = "Không tìm thấy thiết bị. Hãy kiểm tra ESP32 đã bật nguồn chưa."
                btnScan.isEnabled = true
            }
        }, 10000)

        val scanSettings = android.bluetooth.le.ScanSettings.Builder()
            .setScanMode(android.bluetooth.le.ScanSettings.SCAN_MODE_LOW_LATENCY)
            .setReportDelay(0)
            .build()

        scanner.startScan(null, scanSettings, scanCallback)
    }

    private fun stopScan() {
        if (!isScanning) return
        isScanning = false
        bluetoothAdapter?.bluetoothLeScanner?.stopScan(scanCallback)
    }

    private val scanCallback = object : ScanCallback() {
        override fun onScanResult(callbackType: Int, result: ScanResult) {
            val scanRecord = result.scanRecord
            // Đọc tên từ gói tin quảng bá (ScanRecord) trước, tránh lỗi null của device.name
            val advertisedName = scanRecord?.deviceName ?: result.device.name ?: ""

            // Kiểm tra UUID dịch vụ
            val hasTargetUuid = scanRecord?.serviceUuids?.any {
                it.uuid.toString().equals(SERVICE_UUID.toString(), ignoreCase = true)
            } ?: false

            if (advertisedName.contains("FallLogger", ignoreCase = true) ||
                advertisedName.contains("ESP32", ignoreCase = true) ||
                hasTargetUuid
            ) {
                stopScan()
                val displayName = if (advertisedName.isNotEmpty()) advertisedName else "ESP32-S3 (${result.device.address})"
                tvConnectionStatus.text = "Tìm thấy: $displayName. Đang kết nối..."
                connectGatt(result.device)
            }
        }

        override fun onScanFailed(errorCode: Int) {
            runOnUiThread {
                isScanning = false
                btnScan.isEnabled = true
                tvConnectionStatus.text = "Lỗi quét BLE (Mã lỗi: $errorCode). Hãy tắt/bật lại Bluetooth."
            }
        }
    }

    private fun connectGatt(device: BluetoothDevice) {
        // Sử dụng TRANSPORT_LE để tránh lỗi kết nối Status 133 trên Android
        bluetoothGatt = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            device.connectGatt(this, false, gattCallback, BluetoothDevice.TRANSPORT_LE)
        } else {
            device.connectGatt(this, false, gattCallback)
        }
    }

    private fun disconnectDevice() {
        bluetoothGatt?.disconnect()
        bluetoothGatt?.close()
        bluetoothGatt = null
        targetCharacteristic = null
        isConnected = false
        updateConnectionUI(false, "Đã ngắt kết nối")
    }

    private val gattCallback = object : BluetoothGattCallback() {
        override fun onConnectionStateChange(gatt: BluetoothGatt, status: Int, newState: Int) {
            runOnUiThread {
                if (newState == BluetoothProfile.STATE_CONNECTED) {
                    isConnected = true
                    tvConnectionStatus.text = "Đã nối ${gatt.device.name ?: "ESP32"}. Đang tìm dịch vụ..."
                    btnDisconnect.isEnabled = true
                    btnScan.isEnabled = false
                    gatt.discoverServices()
                } else if (newState == BluetoothProfile.STATE_DISCONNECTED) {
                    isConnected = false
                    updateConnectionUI(false, "Đã mất kết nối với thiết bị")
                    stopLocalTimer()
                }
            }
        }

        override fun onServicesDiscovered(gatt: BluetoothGatt, status: Int) {
            if (status == BluetoothGatt.GATT_SUCCESS) {
                val service = gatt.getService(SERVICE_UUID)
                val characteristic = service?.getCharacteristic(CHARACTERISTIC_UUID)

                if (characteristic != null) {
                    targetCharacteristic = characteristic

                    // Xin tăng MTU lên 256 bytes để nhận JSON đầy đủ trong 1 gói
                    gatt.requestMtu(256)

                    // Bật Notify từ ESP32
                    gatt.setCharacteristicNotification(characteristic, true)
                    val descriptor = characteristic.getDescriptor(CCCD_UUID)
                    if (descriptor != null) {
                        descriptor.value = BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE
                        gatt.writeDescriptor(descriptor)
                    }

                    runOnUiThread {
                        updateConnectionUI(true, "Sẵn sàng (Kết nối: ${gatt.device.name ?: "ESP32-S3"})")
                        // Yêu cầu ESP32 cập nhật trạng thái ngay
                        sendCommand(JSONObject().apply { put("cmd", "status") })
                    }
                } else {
                    runOnUiThread {
                        tvConnectionStatus.text = "Lỗi: Không tìm thấy UUID Characteristic mong đợi."
                    }
                }
            }
        }

        // Hỗ trợ cả 2 API level cho onCharacteristicChanged
        override fun onCharacteristicChanged(
            gatt: BluetoothGatt,
            characteristic: BluetoothGattCharacteristic,
            value: ByteArray
        ) {
            handleNotificationData(value)
        }

        @Deprecated("Deprecated for API 33")
        override fun onCharacteristicChanged(
            gatt: BluetoothGatt,
            characteristic: BluetoothGattCharacteristic
        ) {
            @Suppress("DEPRECATION")
            val value = characteristic.value ?: return
            handleNotificationData(value)
        }
    }

    private fun handleNotificationData(bytes: ByteArray) {
        try {
            val jsonStr = String(bytes, Charsets.UTF_8)
            val json = JSONObject(jsonStr)
            runOnUiThread { processTelemetryJson(json) }
        } catch (e: Exception) {
            // Chuỗi chưa hoàn chỉnh hoặc không phải JSON
        }
    }

    // ==================== XỬ LÝ GIAO THỨC TELEMETRY JSON ====================

    private fun processTelemetryJson(json: JSONObject) {
        val st = json.optString("st", "idle")
        val imu = json.optInt("imu", 0) == 1
        val sd = json.optInt("sd", 0) == 1
        val hz = json.optDouble("hz", 0.0)
        val mag = json.optDouble("mag", 0.0)
        val rows = json.optLong("rows", 0L)
        val ram = json.optLong("ram", 0L)
        val file = json.optString("file", "")
        val rdy = json.optLong("rdy", 0L)
        val timedOut = json.optInt("to", 0) == 1
        val rerr = json.optInt("rerr", 0) == 1

        // Cập nhật Hardware Status
        tvImuStatus.text = "IMU: " + if (imu) "✅" else "❌"
        tvSdStatus.text = "SD: " + if (sd) "✅" else "❌"
        tvHz.text = "Tần số: %.1f Hz".format(Locale.US, hz)
        tvMag.text = "|a|: %.2f g".format(Locale.US, mag)
        tvRows.text = "Số mẫu: $rows"

        // State Badge & Message
        val idle = st == "idle"
        val stateNameMap = mapOf(
            "idle" to "Rảnh",
            "arming" to "Chuẩn bị",
            "armed" to "Sẵn sàng ngã",
            "capturing" to "Đang thu va chạm",
            "pending" to "Chờ xác nhận",
            "rec" to "Đang thu liên tục",
            "saving" to "Đang ghi SD"
        )
        tvStateBadge.text = stateNameMap[st] ?: st

        var msg = ""
        when (st) {
            "arming" -> msg = "Giữ yên... sẵn sàng sau %.1f s".format(Locale.US, rdy / 1000.0)
            "armed" -> msg = "SẴN SÀNG — hãy thực hiện cú ngã!"
            "capturing" -> msg = "Đã phát hiện va chạm! Đang lưu vào RAM..."
            "pending" -> msg = "Xem lại và chọn Lưu hoặc Bỏ mẫu."
            "rec" -> msg = "Đang thu dữ liệu vào RAM ở Core 1..."
            "saving" -> msg = "Đang xuất toàn bộ dữ liệu từ RAM ra thẻ nhớ SD..."
            "idle" -> {
                if (timedOut) msg = "Quá 30s không phát hiện va chạm. Đã tự hủy."
                else if (rerr) msg = "⚠ Cảnh báo: Lỗi ghi thẻ nhớ SD!"
            }
        }
        tvStatusMsg.text = msg

        if (file.isNotEmpty() && (st == "idle" || st == "rec")) {
            tvSavedResult.text = "File: $file"
        }

        // Quản lý hiển thị Fall Pending
        layoutFallPending.visibility = if (st == "pending") View.VISIBLE else View.GONE

        // Quản lý Timer đếm giờ phía Android
        if (st == "rec" || st == "capturing") {
            startLocalTimer()
        } else {
            stopLocalTimer()
        }

        // Đồng bộ trạng thái Enable/Disable của các nút bấm
        val readyForAction = isConnected && idle && imu && sd
        btnArmFall.isEnabled = readyForAction
        btnTrigFall.isEnabled = (st == "armed")
        btnCancelFall.isEnabled = (st == "arming" || st == "armed" || st == "capturing")

        btnRecRun.isEnabled = readyForAction
        btnRecWalk.isEnabled = readyForAction
        btnRecOther.isEnabled = readyForAction
        btnStopRec.isEnabled = (st == "rec")
    }

    // ==================== GỬI LỆNH XUỐNG ESP32-S3 ====================

    private fun sendCommand(json: JSONObject) {
        val gatt = bluetoothGatt ?: return
        val char = targetCharacteristic ?: return
        val bytes = json.toString().toByteArray(Charsets.UTF_8)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            gatt.writeCharacteristic(
                char,
                bytes,
                BluetoothGattCharacteristic.WRITE_TYPE_DEFAULT
            )
        } else {
            @Suppress("DEPRECATION")
            char.value = bytes
            char.writeType = BluetoothGattCharacteristic.WRITE_TYPE_DEFAULT
            @Suppress("DEPRECATION")
            gatt.writeCharacteristic(char)
        }
    }

    // ==================== TIỆN ÍCH UI & TIMER ====================

    private fun updateConnectionUI(connected: Boolean, statusText: String) {
        tvConnectionStatus.text = statusText
        btnScan.isEnabled = !connected
        btnDisconnect.isEnabled = connected

        if (!connected) {
            tvStateBadge.text = "Chưa kết nối"
            tvImuStatus.text = "IMU: --"
            tvSdStatus.text = "SD: --"
            tvHz.text = "Tần số: -- Hz"
            tvMag.text = "|a|: -- g"
            tvRows.text = "Số mẫu: 0"
            tvStatusMsg.text = ""
            tvSavedResult.text = ""
            layoutFallPending.visibility = View.GONE

            btnArmFall.isEnabled = false
            btnTrigFall.isEnabled = false
            btnCancelFall.isEnabled = false
            btnRecRun.isEnabled = false
            btnRecWalk.isEnabled = false
            btnRecOther.isEnabled = false
            btnStopRec.isEnabled = false
        }
    }

    private fun startLocalTimer() {
        if (!isTimerRunning) {
            isTimerRunning = true
            timerStartTime = SystemClock.elapsedRealtime()
            timerHandler.post(timerRunnable)
        }
    }

    private fun stopLocalTimer() {
        if (isTimerRunning) {
            isTimerRunning = false
            timerHandler.removeCallbacks(timerRunnable)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        stopLocalTimer()
        disconnectDevice()
    }
}
