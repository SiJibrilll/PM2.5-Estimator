from datetime import date, timedelta
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import sklearn
from model_utils import (
    ARTIFACT,
    RAW,
    encode,
    explain_prediction,
    get_coefficients,
    load_bundle,
    predict,
    sample_template_df,
)

st.set_page_config(page_title='Aeris | PM2.5 Estimator', page_icon='🌫️', layout='wide')
st.title('Aeris / PM2.5 Estimator')
st.caption('BEIJING  •  HOURLY AIR QUALITY ESTIMATION')
st.sidebar.header('Aeris')
page = st.sidebar.radio(
    'Navigasi',
    ['PM2.5 Estimator', 'Batch Prediction', 'Historical Analysis', 'About the Model'],
)
st.sidebar.caption('Linear Regression · 17 Features')


@st.cache_resource
def get_model(modified):
    return load_bundle()


@st.cache_data
def load_test_2014(modified):
    path = ARTIFACT.parent / 'test_2014.csv'
    df = pd.read_csv(path)
    df['datetime'] = pd.to_datetime(df[['year', 'month', 'day', 'hour']])
    return df


bundle = None
if ARTIFACT.exists():
    try:
        bundle = get_model(ARTIFACT.stat().st_mtime_ns)
        if bundle.get('sklearn_version') != sklearn.__version__:
            st.warning('Versi scikit-learn berbeda dari saat model diekspor. Samakan versi sebelum demo.')
    except Exception as ex:
        st.error(f'Gagal memuat model: {ex}')
else:
    st.warning('Model belum tersedia. Ekspor dari notebook UTS atau jalankan python train.py terlebih dahulu.')

test_csv_path = ARTIFACT.parent / 'test_2014.csv'


if page == 'PM2.5 Estimator':
    st.subheader('Hourly PM2.5 Estimation')
    st.write('Masukkan cuaca pada jam target dan pengukuran PM2.5 dari jam sebelumnya. Ini bukan pembacaan sensor real-time atau prediksi jauh ke depan.')
    st.caption('Form telah diisi dengan contoh pengukuran historis Beijing pada 3 Januari 2010 pukul 00.00.')
    with st.form('inputs'):
        st.markdown('**01 / Waktu target**')
        a, b = st.columns(2)
        d = a.date_input('Tanggal (waktu lokal Beijing)', value=date(2010, 1, 3), min_value=date(2000, 1, 1), max_value=date(2100, 12, 31))
        h = b.number_input('Jam (0–23)', 0, 23, 0)
        st.markdown('**02 / Kondisi meteorologi**')
        a, b, c = st.columns(3)
        temp = a.number_input('Temperatur (°C)', value=-6.0, step=1.0)
        dewp = b.number_input('Dew point (°C)', value=-7.0, step=1.0)
        pres = c.number_input('Tekanan udara (hPa)', min_value=1.0, value=1027.0, step=1.0)
        a, b, c = st.columns(3)
        iws = a.number_input('Akumulasi kecepatan angin (Iws)', min_value=0.0, value=58.56, step=1.0)
        snow = b.number_input('Akumulasi jam salju (Is)', min_value=0, value=4, step=1)
        rain = c.number_input('Akumulasi jam hujan (Ir)', min_value=0, value=0, step=1)
        wind = st.selectbox('Arah angin (cbwd)', ['NE', 'NW', 'SE', 'cv'], index=2, help='cv = kategori arah angin variabel pada dataset.')
        st.markdown('**03 / Riwayat konsentrasi PM2.5 (µg/m³)**')
        a, b, c = st.columns(3)
        lag1 = a.number_input('1 jam sebelumnya', min_value=0.0, value=126.0)
        lag3 = b.number_input('3 jam sebelumnya', min_value=0.0, value=164.0)
        lag24 = c.number_input('24 jam sebelumnya', min_value=0.0, value=129.0)
        submit = st.form_submit_button('Estimasi PM2.5', type='primary', disabled=bundle is None, use_container_width=True)

    if submit:
        raw = pd.DataFrame([[d.year, d.month, d.day, h, dewp, temp, pres, iws, snow, rain, wind, lag1, lag3, lag24]], columns=RAW)
        try:
            intercept, p, contrib_df = explain_prediction(bundle, raw)
            a, b, c = st.columns(3)
            a.metric('Estimated PM2.5', f'{p:.2f} µg/m³', delta=f'{p - lag1:+.2f} vs 1 jam lalu', delta_color='inverse')
            b.metric('Historical Test MAE', '11.86 µg/m³', help='Rata-rata kesalahan absolut pada test set Beijing tahun 2014, bukan estimasi kesalahan untuk prediksi ini.')
            c.metric('Intercept Model', f'{intercept:.2f} µg/m³', help='Nilai dasar (bias) Linear Regression sebelum ditambahkan kontribusi fitur.')

            if p < 0:
                st.warning('Regresi menghasilkan nilai negatif. Nilai mentah ditampilkan agar perilaku model transparan; jangan tafsirkan sebagai konsentrasi nyata.')
            if dewp > temp:
                st.warning('Dew point melebihi temperatur; periksa input meteorologi.')
            st.caption('Estimasi konsentrasi, bukan indeks AQI atau penilaian risiko kesehatan. Performa historis tidak menjamin akurasi setiap estimasi.')

            st.markdown('---')
            st.markdown('#### Penjelasan Visual Estimasi')
            col_left, col_right = st.columns([1.2, 1])

            with col_left:
                st.markdown('**Kontribusi Fitur terhadap Estimasi Ini (µg/m³)**')
                top_contrib = (
                    contrib_df.loc[contrib_df['AbsKontribusi'] > 1e-6]
                    .sort_values('AbsKontribusi', ascending=False)
                    .head(10)
                    .copy()
                )
                top_contrib['Arah'] = np.where(top_contrib['Kontribusi'] >= 0, 'Menaikkan (+)', 'Menurunkan (−)')
                contrib_chart = (
                    alt.Chart(top_contrib)
                    .mark_bar(cornerRadiusEnd=3)
                    .encode(
                        x=alt.X('Kontribusi:Q', title='Kontribusi (µg/m³)'),
                        y=alt.Y('Label:N', sort='-x', title=None),
                        color=alt.Color(
                            'Arah:N',
                            scale=alt.Scale(domain=['Menaikkan (+)', 'Menurunkan (−)'], range=['#d9534f', '#2b8cbe']),
                            legend=alt.Legend(orient='bottom', title=None),
                        ),
                        tooltip=[
                            alt.Tooltip('Label:N', title='Fitur'),
                            alt.Tooltip('Nilai:Q', title='Nilai fitur', format='.3f'),
                            alt.Tooltip('Koefisien:Q', title='Koefisien', format='.4f'),
                            alt.Tooltip('Kontribusi:Q', title='Kontribusi (µg/m³)', format='+.2f'),
                        ],
                    )
                    .properties(height=320)
                )
                st.altair_chart(contrib_chart, use_container_width=True)
                st.caption(
                    f'Rumus linear: Intercept ({intercept:.2f}) + total kontribusi 17 fitur ({contrib_df["Kontribusi"].sum():+.2f}) = {p:.2f} µg/m³.'
                )

            with col_right:
                st.markdown('**Perbandingan dengan Riwayat PM2.5**')
                traj_df = pd.DataFrame({
                    'Tahap': ['24 jam lalu', '3 jam lalu', '1 jam lalu', 'Estimasi target'],
                    'Urutan': [1, 2, 3, 4],
                    'PM2.5': [lag24, lag3, lag1, p],
                    'Tipe': ['Riwayat', 'Riwayat', 'Riwayat', 'Estimasi'],
                })
                traj_chart = (
                    alt.Chart(traj_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X('Tahap:N', sort=alt.EncodingSortField(field='Urutan'), title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y('PM2.5:Q', title='PM2.5 (µg/m³)'),
                        color=alt.Color(
                            'Tipe:N',
                            scale=alt.Scale(domain=['Riwayat', 'Estimasi'], range=['#6baed6', '#e6550d']),
                            legend=alt.Legend(orient='bottom', title=None),
                        ),
                        tooltip=[
                            alt.Tooltip('Tahap:N', title='Waktu'),
                            alt.Tooltip('PM2.5:Q', title='PM2.5 (µg/m³)', format='.2f'),
                        ],
                    )
                    .properties(height=320)
                )
                st.altair_chart(traj_chart, use_container_width=True)
                st.caption('Membandingkan tiga input lag historis dengan hasil estimasi pada jam target.')

            with st.expander('Model Performance & Limitations'):
                st.write('Evaluasi data Beijing tahun 2014 menunjukkan kesalahan model cenderung meningkat pada konsentrasi PM2.5 aktual yang lebih tinggi. Model dilatih dengan data Beijing tahun 2010–2012; penerapan pada lokasi atau periode lain belum divalidasi.')
                st.table(pd.DataFrame({'PM2.5 aktual (µg/m³)': ['≤ 150', '> 150–300', '> 300'], 'MAE (µg/m³)': [9.582, 18.371, 28.378], 'RMSE (µg/m³)': [16.184, 29.856, 45.637]}))
                st.caption('Kelompok berdasarkan nilai aktual pada test set, bukan hasil estimasi. Rentang ini bukan kategori kesehatan.')
            with st.expander('Lihat 17 fitur & kontribusi lengkap'):
                st.dataframe(
                    contrib_df[['Label', 'Fitur', 'Nilai', 'Koefisien', 'Kontribusi']].sort_values('Kontribusi', key=abs, ascending=False),
                    use_container_width=True,
                    hide_index=True,
                )
        except Exception as e:
            st.error(str(e))


elif page == 'Batch Prediction':
    st.subheader('Batch PM2.5 Prediction (CSV Upload)')
    st.write(
        'Unggah file CSV berisi banyak baris kondisi cuaca dan riwayat lag PM2.5 untuk mendapatkan estimasi sekaligus. '
        'Kolom wajib: `' + '`, `'.join(RAW) + '`.'
    )

    template_df = sample_template_df()
    col_dl, col_info = st.columns([1, 2])
    with col_dl:
        st.download_button(
            'Unduh Template CSV',
            template_df.to_csv(index=False).encode('utf-8'),
            file_name='template_pm25_batch.csv',
            mime='text/csv',
            use_container_width=True,
        )
    with col_info:
        st.caption('Gunakan template ini sebagai contoh format kolom dan tipe data (arah angin `cbwd`: NE, NW, SE, atau cv).')

    uploaded = st.file_uploader('Pilih file CSV', type=['csv'], disabled=bundle is None)

    if uploaded is not None and bundle is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            preds = predict(bundle, batch_df)
            result_df = batch_df.copy()
            result_df.insert(0, 'datetime', preds.index)
            result_df['Estimated_PM2.5'] = preds.to_numpy()

            neg_count = int((result_df['Estimated_PM2.5'] < 0).sum())
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric('Jumlah Baris', f'{len(result_df):,}')
            m2.metric('Rata-rata', f'{result_df["Estimated_PM2.5"].mean():.2f} µg/m³')
            m3.metric('Median', f'{result_df["Estimated_PM2.5"].median():.2f} µg/m³')
            m4.metric('Minimum', f'{result_df["Estimated_PM2.5"].min():.2f} µg/m³')
            m5.metric('Maksimum', f'{result_df["Estimated_PM2.5"].max():.2f} µg/m³')

            if neg_count > 0:
                st.warning(
                    f'Terdapat {neg_count} baris dengan estimasi negatif. Nilai mentah tetap ditampilkan agar perilaku model transparan.'
                )

            st.markdown('#### Ringkasan Visual Batch')
            v1, v2 = st.columns(2)
            with v1:
                st.markdown('**Tren Estimasi PM2.5 per Waktu**')
                trend_df = result_df.sort_values('datetime')
                trend_chart = (
                    alt.Chart(trend_df)
                    .mark_line(point=len(trend_df) <= 72, color='#2b8cbe')
                    .encode(
                        x=alt.X('datetime:T', title='Waktu'),
                        y=alt.Y('Estimated_PM2.5:Q', title='Estimated PM2.5 (µg/m³)'),
                        tooltip=[
                            alt.Tooltip('datetime:T', title='Waktu', format='%Y-%m-%d %H:%M'),
                            alt.Tooltip('Estimated_PM2.5:Q', title='Estimasi (µg/m³)', format='.2f'),
                            alt.Tooltip('PM_2.5_Lag_1:Q', title='Lag 1 jam', format='.2f'),
                        ],
                    )
                    .properties(height=300)
                )
                st.altair_chart(trend_chart, use_container_width=True)

            with v2:
                st.markdown('**Distribusi Estimasi PM2.5**')
                hist_chart = (
                    alt.Chart(result_df)
                    .mark_bar(color='#6baed6', cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X('Estimated_PM2.5:Q', bin=alt.Bin(maxbins=25), title='Estimated PM2.5 (µg/m³)'),
                        y=alt.Y('count():Q', title='Jumlah Jam'),
                        tooltip=[
                            alt.Tooltip('Estimated_PM2.5:Q', bin=alt.Bin(maxbins=25), title='Rentang (µg/m³)'),
                            alt.Tooltip('count():Q', title='Jumlah Baris'),
                        ],
                    )
                    .properties(height=300)
                )
                st.altair_chart(hist_chart, use_container_width=True)

            st.markdown('#### Tabel Hasil Estimasi')
            st.dataframe(result_df, use_container_width=True)
            st.download_button(
                'Unduh Hasil Batch CSV',
                result_df.to_csv(index=False).encode('utf-8'),
                file_name='hasil_batch_pm25.csv',
                mime='text/csv',
                type='primary',
            )
        except Exception as e:
            st.error(f'Gagal memproses CSV: {e}')
    elif uploaded is None:
        with st.expander('Pratinjau format CSV template'):
            st.dataframe(template_df, use_container_width=True, hide_index=True)


elif page == 'Historical Analysis':
    st.subheader('Historical Analysis · Beijing 2014')
    st.write('Bandingkan hasil inferensi aplikasi dengan konsentrasi aktual pada test set Beijing (2014).')
    if test_csv_path.exists() and bundle is not None:
        df = load_test_2014(test_csv_path.stat().st_mtime_ns)
        min_day = df['datetime'].dt.date.min()
        max_day = df['datetime'].dt.date.max()
        default_end = min(min_day + timedelta(days=2), max_day)

        c1, c2 = st.columns([2, 1])
        date_range = c1.date_input(
            'Rentang tanggal pengujian (2014)',
            value=(min_day, default_end),
            min_value=min_day,
            max_value=max_day,
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_day, end_day = date_range
        elif isinstance(date_range, tuple) and len(date_range) == 1:
            start_day = end_day = date_range[0]
        else:
            start_day = end_day = date_range

        sub = df.loc[(df['datetime'].dt.date >= start_day) & (df['datetime'].dt.date <= end_day)].copy()
        if sub.empty:
            st.warning('Tidak ada data pada rentang tanggal tersebut.')
        else:
            p = predict(bundle, sub[RAW])
            chart_df = pd.DataFrame({
                'datetime': p.index,
                'hour': sub['hour'].to_numpy(),
                'Aktual': sub['Actual'].to_numpy(),
                'Estimasi': p.to_numpy(),
            })
            chart_df['Error'] = chart_df['Estimasi'] - chart_df['Aktual']
            chart_df['AbsError'] = chart_df['Error'].abs()

            mae = float(chart_df['AbsError'].mean())
            rmse = float(np.sqrt(np.mean(chart_df['Error'] ** 2)))
            bias = float(chart_df['Error'].mean())
            m1, m2, m3, m4 = st.columns(4)
            m1.metric('MAE Periode Terpilih', f'{mae:.2f} µg/m³')
            m2.metric('RMSE Periode Terpilih', f'{rmse:.2f} µg/m³')
            m3.metric('Bias (Estimasi − Aktual)', f'{bias:+.2f} µg/m³')
            m4.metric('Jumlah Jam', f'{len(chart_df):,}')

            long_df = chart_df.melt(id_vars=['datetime'], value_vars=['Aktual', 'Estimasi'], var_name='Seri', value_name='PM2.5')
            line_chart = (
                alt.Chart(long_df)
                .mark_line(strokeWidth=2)
                .encode(
                    x=alt.X('datetime:T', title='Waktu'),
                    y=alt.Y('PM2.5:Q', title='PM2.5 (µg/m³)'),
                    color=alt.Color(
                        'Seri:N',
                        scale=alt.Scale(domain=['Aktual', 'Estimasi'], range=['#1f77b4', '#ff7f0e']),
                        legend=alt.Legend(orient='top', title=None),
                    ),
                    tooltip=[
                        alt.Tooltip('datetime:T', title='Waktu', format='%Y-%m-%d %H:%M'),
                        alt.Tooltip('Seri:N', title='Seri'),
                        alt.Tooltip('PM2.5:Q', title='PM2.5 (µg/m³)', format='.2f'),
                    ],
                )
                .properties(height=320)
            )
            st.altair_chart(line_chart, use_container_width=True)

            st.markdown('#### Diagnostik Error')
            d1, d2 = st.columns(2)
            with d1:
                st.markdown('**Aktual vs. Estimasi (Garis Ideal y = x)**')
                max_val = float(max(chart_df['Aktual'].max(), chart_df['Estimasi'].max(), 10.0))
                min_val = float(min(chart_df['Aktual'].min(), chart_df['Estimasi'].min(), 0.0))
                diag_df = pd.DataFrame({'x': [min_val, max_val], 'y': [min_val, max_val]})
                scatter = (
                    alt.Chart(chart_df)
                    .mark_circle(size=45, opacity=0.65, color='#2b8cbe')
                    .encode(
                        x=alt.X('Aktual:Q', title='Aktual (µg/m³)'),
                        y=alt.Y('Estimasi:Q', title='Estimasi (µg/m³)'),
                        tooltip=[
                            alt.Tooltip('datetime:T', title='Waktu', format='%Y-%m-%d %H:%M'),
                            alt.Tooltip('Aktual:Q', format='.2f'),
                            alt.Tooltip('Estimasi:Q', format='.2f'),
                            alt.Tooltip('Error:Q', title='Error', format='+.2f'),
                        ],
                    )
                )
                identity = (
                    alt.Chart(diag_df)
                    .mark_line(strokeDash=[5, 5], color='#888888')
                    .encode(x='x:Q', y='y:Q')
                )
                st.altair_chart((scatter + identity).properties(height=300), use_container_width=True)

            with d2:
                st.markdown('**Rata-rata Error Absolut (MAE) per Jam**')
                hourly_err = chart_df.groupby('hour', as_index=False)['AbsError'].mean()
                err_bar = (
                    alt.Chart(hourly_err)
                    .mark_bar(color='#e6550d', cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X('hour:O', title='Jam (0–23)'),
                        y=alt.Y('AbsError:Q', title='MAE (µg/m³)'),
                        tooltip=[
                            alt.Tooltip('hour:O', title='Jam'),
                            alt.Tooltip('AbsError:Q', title='MAE (µg/m³)', format='.2f'),
                        ],
                    )
                    .properties(height=300)
                )
                st.altair_chart(err_bar, use_container_width=True)

            st.dataframe(chart_df.set_index('datetime')[['Aktual', 'Estimasi', 'Error']], use_container_width=True)
            st.download_button(
                'Unduh hasil CSV',
                chart_df.set_index('datetime')[['Aktual', 'Estimasi', 'Error']].to_csv().encode('utf-8'),
                'hasil_estimasi.csv',
                'text/csv',
            )
    else:
        st.info('Ekspor test_2014.csv dari notebook atau jalankan train.py untuk mengaktifkan halaman ini.')


else:
    st.subheader('About the Model')
    st.write('Linear Regression dipilih dari tiga model berdasarkan RMSE validation 2013 terendah.')
    comp_df = pd.DataFrame({
        'Model': ['Linear Regression', 'Random Forest', 'KNN Regressor'],
        'MAE': [13.071, 13.311, 21.871],
        'RMSE': [23.833, 26.241, 35.083],
        'R²': [0.941, 0.928, 0.872],
    })

    c_tbl, c_viz = st.columns([1, 1.3])
    with c_tbl:
        st.table(comp_df)
        st.caption('Metrik berasal dari evaluasi model sebelumnya, bukan hasil pengujian baru.')
    with c_viz:
        comp_long = comp_df.melt(id_vars=['Model'], value_vars=['MAE', 'RMSE'], var_name='Metrik', value_name='Nilai')
        comp_chart = (
            alt.Chart(comp_long)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X('Model:N', sort=['Linear Regression', 'Random Forest', 'KNN Regressor'], title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y('Nilai:Q', title='Error (µg/m³) — lebih rendah lebih baik'),
                xOffset='Metrik:N',
                color=alt.Color('Metrik:N', scale=alt.Scale(domain=['MAE', 'RMSE'], range=['#6baed6', '#1f77b4'])),
                tooltip=['Model:N', 'Metrik:N', alt.Tooltip('Nilai:Q', format='.3f')],
            )
            .properties(height=250, title='Perbandingan Error Validation 2013')
        )
        st.altair_chart(comp_chart, use_container_width=True)

    a, b, c = st.columns(3)
    a.metric('Test MAE', '11.858')
    b.metric('Test RMSE', '21.200')
    c.metric('Test R²', '0.948')

    if bundle is not None:
        st.markdown('---')
        st.markdown('#### Pengaruh Fitur pada Model Linear Regression')
        ref_raw = load_test_2014(test_csv_path.stat().st_mtime_ns)[RAW] if test_csv_path.exists() else None
        coef_df = get_coefficients(bundle, reference_raw=ref_raw)
        if 'EfekTerstandar' in coef_df.columns:
            plot_col = 'EfekTerstandar'
            x_title = 'Efek Terstandar: Koefisien × Std. Dev. Test 2014 (µg/m³)'
            st.caption(
                'Karena satuan tiap fitur berbeda (mis. hPa vs °C vs µg/m³), grafik menampilkan efek terstandar agar besar pengaruh antar fitur dapat dibandingkan.'
            )
        else:
            plot_col = 'Koefisien'
            x_title = 'Koefisien Mentah (µg/m³ per 1 satuan fitur)'

        coef_plot = coef_df.copy()
        coef_plot['Arah'] = np.where(coef_plot[plot_col] >= 0, 'Positif (+)', 'Negatif (−)')
        coef_chart = (
            alt.Chart(coef_plot)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X(f'{plot_col}:Q', title=x_title),
                y=alt.Y('Label:N', sort='-x', title=None),
                color=alt.Color(
                    'Arah:N',
                    scale=alt.Scale(domain=['Positif (+)', 'Negatif (−)'], range=['#d9534f', '#2b8cbe']),
                    legend=alt.Legend(orient='bottom', title=None),
                ),
                tooltip=[
                    alt.Tooltip('Label:N', title='Fitur'),
                    alt.Tooltip('Koefisien:Q', title='Koefisien mentah', format='.4f'),
                    alt.Tooltip(f'{plot_col}:Q', title='Nilai grafik', format='+.3f'),
                ],
            )
            .properties(height=420)
        )
        st.altair_chart(coef_chart, use_container_width=True)
        with st.expander('Lihat tabel koefisien mentah lengkap'):
            st.dataframe(coef_df, use_container_width=True, hide_index=True)

    st.markdown('**Alur deployment:** Input → validasi → cyclic encoding jam/bulan + one-hot arah angin → 17 fitur → model joblib → estimasi.')
    st.write('Keterbatasan: memerlukan pengukuran PM2.5 historis, belum terhubung API sensor, dan generalisasi ke lokasi/waktu lain belum diuji. Pada evaluasi tahun 2014, error meningkat pada kelompok konsentrasi aktual yang lebih tinggi.')
    st.caption('Sumber dataset: Chen, S. (2015). Beijing PM2.5. UCI Machine Learning Repository. DOI: 10.24432/C5JS49.')
