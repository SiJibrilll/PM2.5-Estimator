from datetime import date
import numpy as np
import pandas as pd
import streamlit as st
import sklearn
from model_utils import ARTIFACT, RAW, load_bundle, predict, encode

st.set_page_config(page_title='Aeris | PM2.5 Estimator',page_icon='🌫️',layout='wide')
st.title('Aeris / PM2.5 Estimator')
st.caption('BEIJING  •  HOURLY AIR QUALITY ESTIMATION')
st.sidebar.header('Aeris')
page=st.sidebar.radio('Navigasi',['PM2.5 Estimator','Historical Analysis','About the Model'])
st.sidebar.caption('Linear Regression · 17 Features')

@st.cache_resource
def get_model(modified):
    return load_bundle()

bundle=None
if ARTIFACT.exists():
    try:
        bundle=get_model(ARTIFACT.stat().st_mtime_ns)
        if bundle.get('sklearn_version') != sklearn.__version__:
            st.warning('Versi scikit-learn berbeda dari saat model diekspor. Samakan versi sebelum demo.')
    except Exception as ex:
        st.error(f'Gagal memuat model: {ex}')
else:
    st.warning('Model belum tersedia. Ekspor dari notebook UTS atau jalankan python train.py terlebih dahulu.')

if page=='PM2.5 Estimator':
    st.subheader('Hourly PM2.5 Estimation')
    st.write('Masukkan cuaca pada jam target dan pengukuran PM2.5 dari jam sebelumnya. Ini bukan pembacaan sensor real-time atau prediksi jauh ke depan.')
    st.caption('Form telah diisi dengan contoh pengukuran historis Beijing pada 3 Januari 2010 pukul 00.00.')
    with st.form('inputs'):
        st.markdown('**01 / Waktu target**')
        a,b=st.columns(2)
        d=a.date_input('Tanggal (waktu lokal Beijing)',value=date(2010,1,3),min_value=date(2000,1,1),max_value=date(2100,12,31))
        h=b.number_input('Jam (0–23)',0,23,0)
        st.markdown('**02 / Kondisi meteorologi**')
        a,b,c=st.columns(3)
        temp=a.number_input('Temperatur (°C)',value=-6.0,step=1.0)
        dewp=b.number_input('Dew point (°C)',value=-7.0,step=1.0)
        pres=c.number_input('Tekanan udara (hPa)',min_value=1.0,value=1027.0,step=1.0)
        a,b,c=st.columns(3)
        iws=a.number_input('Akumulasi kecepatan angin (Iws)',min_value=0.0,value=58.56,step=1.0)
        snow=b.number_input('Akumulasi jam salju (Is)',min_value=0,value=4,step=1)
        rain=c.number_input('Akumulasi jam hujan (Ir)',min_value=0,value=0,step=1)
        wind=st.selectbox('Arah angin (cbwd)',['NE','NW','SE','cv'],index=2,help='cv = kategori arah angin variabel pada dataset.')
        st.markdown('**03 / Riwayat konsentrasi PM2.5 (µg/m³)**')
        a,b,c=st.columns(3)
        lag1=a.number_input('1 jam sebelumnya',min_value=0.0,value=126.0)
        lag3=b.number_input('3 jam sebelumnya',min_value=0.0,value=164.0)
        lag24=c.number_input('24 jam sebelumnya',min_value=0.0,value=129.0)
        submit=st.form_submit_button('Estimasi PM2.5',type='primary',disabled=bundle is None,use_container_width=True)
    if submit:
        raw=pd.DataFrame([[d.year,d.month,d.day,h,dewp,temp,pres,iws,snow,rain,wind,lag1,lag3,lag24]],columns=RAW)
        try:
            p=float(predict(bundle,raw).iloc[0])
            a,b=st.columns(2)
            a.metric('Estimated PM2.5',f'{p:.2f} µg/m³')
            b.metric('Historical Test MAE','11.86 µg/m³',help='Rata-rata kesalahan absolut pada test set Beijing tahun 2014, bukan estimasi kesalahan untuk prediksi ini.')
            if p<0: st.warning('Regresi menghasilkan nilai negatif. Nilai mentah ditampilkan agar perilaku model transparan; jangan tafsirkan sebagai konsentrasi nyata.')
            st.caption('Estimasi konsentrasi, bukan indeks AQI atau penilaian risiko kesehatan. Performa historis tidak menjamin akurasi setiap estimasi.')
            with st.expander('Model Performance & Limitations'):
                st.write('Evaluasi data Beijing tahun 2014 menunjukkan kesalahan model cenderung meningkat pada konsentrasi PM2.5 aktual yang lebih tinggi. Model dilatih dengan data Beijing tahun 2010–2012; penerapan pada lokasi atau periode lain belum divalidasi.')
                st.table(pd.DataFrame({'PM2.5 aktual (µg/m³)':['≤ 150','> 150–300','> 300'],'MAE (µg/m³)':[9.582,18.371,28.378],'RMSE (µg/m³)':[16.184,29.856,45.637]}))
                st.caption('Kelompok berdasarkan nilai aktual pada test set, bukan hasil estimasi. Rentang ini bukan kategori kesehatan.')
            if dewp>temp: st.warning('Dew point melebihi temperatur; periksa input meteorologi.')
            with st.expander('Lihat 17 fitur yang dikirim ke model'):
                st.dataframe(encode(raw).T.rename(columns={encode(raw).index[0]:'Nilai'}),use_container_width=True)
        except Exception as e: st.error(str(e))

elif page=='Historical Analysis':
    st.subheader('Historical Analysis · Beijing 2014')
    st.write('Bandingkan hasil inferensi aplikasi dengan konsentrasi aktual pada test set Beijing (2014).')
    path=ARTIFACT.parent/'test_2014.csv'
    if path.exists() and bundle is not None:
        df=pd.read_csv(path)
        ts=pd.to_datetime(df[['year','month','day','hour']]); days=sorted(ts.dt.date.unique())
        chosen=st.selectbox('Tanggal pengujian',days)
        sub=df.loc[ts.dt.date==chosen].copy()
        p=predict(bundle,sub); chart=pd.DataFrame({'Aktual':sub['Actual'].to_numpy(),'Estimasi':p.to_numpy()},index=p.index)
        st.metric('MAE pada tanggal terpilih',f'{(chart.Aktual-chart.Estimasi).abs().mean():.2f} µg/m³')
        st.line_chart(chart.reindex(pd.date_range(str(chosen),periods=24,freq='h')))
        st.dataframe(chart,use_container_width=True)
        st.download_button('Unduh hasil CSV',chart.to_csv().encode(),'hasil_estimasi.csv','text/csv')
    else: st.info('Ekspor test_2014.csv dari notebook atau jalankan train.py untuk mengaktifkan halaman ini.')
else:
    st.subheader('About the Model')
    st.write('Linear Regression dipilih dari tiga model berdasarkan RMSE validation 2013 terendah.')
    st.table(pd.DataFrame({'Model':['Linear Regression','Random Forest','KNN Regressor'],'MAE':[13.071,13.311,21.871],'RMSE':[23.833,26.241,35.083],'R²':[.941,.928,.872]}))
    st.caption('Metrik berasal dari evaluasi model sebelumnya, bukan hasil pengujian baru.')
    a,b,c=st.columns(3); a.metric('Test MAE','11.858'); b.metric('Test RMSE','21.200'); c.metric('Test R²','0.948')
    st.markdown('**Alur deployment:** Input → validasi → cyclic encoding jam/bulan + one-hot arah angin → 17 fitur → model joblib → estimasi.')
    st.write('Keterbatasan: memerlukan pengukuran PM2.5 historis, belum terhubung API sensor, dan generalisasi ke lokasi/waktu lain belum diuji. Pada evaluasi tahun 2014, error meningkat pada kelompok konsentrasi aktual yang lebih tinggi.')
    st.caption('Sumber dataset: Chen, S. (2015). Beijing PM2.5. UCI Machine Learning Repository. DOI: 10.24432/C5JS49.')
